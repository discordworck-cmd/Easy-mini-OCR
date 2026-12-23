# -*- coding: utf-8 -*-
"""
Предобучение факторизованной сети CombatObserverNet на мультимасштабных 3D-сценах Minecraft.

Что учится (никаких эвристик «по цвету» в приложении — всё это знание живёт в весах):
  • entity  — есть ли в кадре боевая сущность (8 типов мобов, любой биом/освещение, красная вспышка урона)
  • reach   — стоит ли сущность под перекрестием в радиусе удара (с упреждением)
  • bbox    — нейросетевой хитбокс цели в широком окне
  • timing  — готов ли меч (по тактическим входам; визуальный ствол этой головы не видит)
  • combo   — приём после удара
  • strike  — итоговая согласованность p_entity * p_reach * p_timing
Жёсткие негативы: Луна/Солнце, цветы, деревья, каменные колонны, пустые биомы.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))

from combat_brain import (  # noqa: E402
    DISTRACTORS,
    ENTITY_VIS_THRESHOLD,
    MOB_ARCHETYPES,
    STRIKE_THRESHOLD,
    CombatObserverNet,
    generate_combat_pretrain_data,
)

OUT_PATH = DIR / "pvp_combat_brain.pt"


def _gen_chunk(args):
    n, seed = args
    torch.set_num_threads(1)
    return generate_combat_pretrain_data(n, seed=seed)


def generate_parallel(n_total: int, base_seed: int, workers: int) -> Dict[str, torch.Tensor]:
    """Параллельная генерация датасета (каждый процесс — свой seed, чанки по ~600 кадров)."""
    chunk = 600
    jobs = []
    left = n_total
    k = 0
    while left > 0:
        m = min(chunk, left)
        jobs.append((m, base_seed + 1009 * k))
        left -= m
        k += 1
    if workers <= 1:
        parts = [_gen_chunk(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            parts = pool.map(_gen_chunk, jobs, chunksize=1)
    return {key: torch.cat([p[key] for p in parts], dim=0) for key in parts[0]}


def bbox_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 + (1 - IoU) только для кадров с реальной сущностью."""
    if float(mask.sum()) < 1:
        return pred.sum() * 0.0
    p = pred[mask]
    t = tgt[mask]
    l1 = F.smooth_l1_loss(p, t, beta=0.02)
    ix1 = torch.maximum(p[:, 0], t[:, 0])
    iy1 = torch.maximum(p[:, 1], t[:, 1])
    ix2 = torch.minimum(p[:, 2], t[:, 2])
    iy2 = torch.minimum(p[:, 3], t[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = (p[:, 2] - p[:, 0]).clamp(min=0) * (p[:, 3] - p[:, 1]).clamp(min=0)
    area_t = (t[:, 2] - t[:, 0]).clamp(min=0) * (t[:, 3] - t[:, 1]).clamp(min=0)
    iou = inter / (area_p + area_t - inter + 1e-6)
    return l1 * 4.0 + (1.0 - iou).mean()


def compute_loss(model: CombatObserverNet, b: Dict[str, torch.Tensor]) -> torch.Tensor:
    out = model(b["vis"], b["kin"], b["tac"])
    ent = b["y_entity"]
    l_ent = F.binary_cross_entropy_with_logits(out["entity_logit"], ent)
    l_reach = F.binary_cross_entropy_with_logits(out["reach_logit"], b["y_reach"])
    l_time = F.binary_cross_entropy_with_logits(out["timing_logit"], b["y_timing"])
    l_box = bbox_loss(out["bbox"], b["y_bbox"], ent > 0.5)
    m = ent > 0.5
    l_combo = F.cross_entropy(out["combo_logits"][m], b["y_combo"][m]) if bool(m.any()) else out["combo_logits"].sum() * 0.0
    p = out["p_strike"].clamp(1e-5, 1 - 1e-5)
    l_strike = F.binary_cross_entropy(p, b["y_strike"])
    return l_ent * 1.4 + l_reach * 1.0 + l_time * 0.6 + l_box * 0.9 + l_combo * 0.25 + l_strike * 0.8


@torch.no_grad()
def evaluate(model: CombatObserverNet, d: Dict[str, torch.Tensor]) -> Dict[str, float]:
    model.eval()
    out = model(d["vis"], d["kin"], d["tac"])
    ent = d["y_entity"] > 0.5
    pe = out["p_entity"]
    res: Dict[str, float] = {}
    res["entity_acc"] = float(((pe >= 0.5) == ent).float().mean()) * 100
    res["mob_recall"] = float((pe[ent] >= 0.5).float().mean()) * 100
    res["false_alarm"] = float((pe[~ent] >= 0.5).float().mean()) * 100
    res["reach_acc"] = float(((out["p_reach"] >= 0.5) == (d["y_reach"] > 0.5)).float().mean()) * 100
    res["timing_acc"] = float(((out["p_timing"] >= 0.5) == (d["y_timing"] > 0.5)).float().mean()) * 100
    pred = out["p_strike"] >= STRIKE_THRESHOLD
    y = d["y_strike"] > 0.5
    tp = float((pred & y).sum())
    res["strike_prec"] = tp / max(float(pred.sum()), 1.0) * 100
    res["strike_rec"] = tp / max(float(y.sum()), 1.0) * 100
    # IoU нейро-хитбокса
    p = out["bbox"][ent]
    t = d["y_bbox"][ent]
    ix = (torch.minimum(p[:, 2], t[:, 2]) - torch.maximum(p[:, 0], t[:, 0])).clamp(min=0)
    iy = (torch.minimum(p[:, 3], t[:, 3]) - torch.maximum(p[:, 1], t[:, 1])).clamp(min=0)
    inter = ix * iy
    ap = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    at = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
    res["bbox_iou"] = float((inter / (ap + at - inter + 1e-6)).mean()) * 100
    res["combo_acc"] = float((out["combo_logits"][ent].argmax(1) == d["y_combo"][ent]).float().mean()) * 100
    # По классам: доля срабатываний entity
    per: Dict[str, float] = {}
    names: List[str] = list(MOB_ARCHETYPES) + [f"помеха:{n}" for n in DISTRACTORS]
    for k, name in enumerate(names):
        mk = d["y_kind"] == k
        if int(mk.sum()) >= 5:
            per[name] = float((pe[mk] >= 0.5).float().mean()) * 100
    res["per_class"] = per  # type: ignore[assignment]
    return res


def print_eval(tag: str, r: Dict[str, float]) -> None:
    print(
        f"   [{tag}] сущность={r['entity_acc']:.1f}% (мобы найдены {r['mob_recall']:.1f}%, ложные тревоги {r['false_alarm']:.1f}%) | "
        f"досягаемость={r['reach_acc']:.1f}% | тайминг={r['timing_acc']:.1f}% | "
        f"удар: точн.={r['strike_prec']:.1f}% полн.={r['strike_rec']:.1f}% | IoU хитбокса={r['bbox_iou']:.1f}% | комбо={r['combo_acc']:.1f}%",
        flush=True,
    )


def main() -> None:
    n_train = int(os.environ.get("PVP_TRAIN_N", "24000"))
    n_test = int(os.environ.get("PVP_TEST_N", "3000"))
    epochs = int(os.environ.get("PVP_EPOCHS", "14"))
    workers = max(1, min((os.cpu_count() or 2) - 1, 8))

    t0 = time.perf_counter()
    print(f"1) Генерация {n_train} обучающих + {n_test} проверочных 3D-сцен ({workers} процессов)...", flush=True)
    tr = generate_parallel(n_train, 2026, workers)
    te = generate_parallel(n_test, 909090, workers)
    print(
        f"   Готово за {time.perf_counter() - t0:.0f} с | мобов {tr['y_entity'].mean()*100:.0f}% | "
        f"цель под прицелом {tr['y_reach'].mean()*100:.0f}% | момент удара {tr['y_strike'].mean()*100:.1f}%",
        flush=True,
    )

    torch.set_num_threads(max(1, os.cpu_count() or 2))
    torch.manual_seed(2026)
    model = CombatObserverNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"2) Обучение CombatObserverNet ({n_params:,} параметров, {epochs} эпох)...", flush=True)

    train_params = [p for n, p in model.named_parameters() if not n.startswith("online_adapter")]
    opt = torch.optim.AdamW(train_params, lr=2.2e-3, weight_decay=1e-4)
    steps_per_epoch = (n_train + 255) // 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.2e-3, total_steps=epochs * steps_per_epoch, pct_start=0.15)

    t1 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        loss_sum = 0.0
        for i in range(0, n_train, 256):
            idx = perm[i : i + 256]
            batch = {k: v[idx] for k, v in tr.items()}
            opt.zero_grad()
            loss = compute_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
        msg = f"   Эпоха {ep:2d}/{epochs} | loss={loss_sum / steps_per_epoch:.4f} | {time.perf_counter() - t1:.0f} с"
        print(msg, flush=True)
        if ep in (1, 5, 10, epochs):
            print_eval(f"эп.{ep}", evaluate(model, te))

    final = evaluate(model, te)
    print("\n   Доля срабатываний «сущность» по классам (мобы должны быть ~100%, помехи ~0%):", flush=True)
    for name, v in final["per_class"].items():  # type: ignore[union-attr]
        print(f"     {name:>16s}: {v:5.1f}%", flush=True)

    torch.save({"model_state": model.state_dict(), "arch": "factored_v2"}, OUT_PATH)
    print(f"\nГотово за {time.perf_counter() - t1:.0f} с! Веса: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
