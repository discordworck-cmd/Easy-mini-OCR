# -*- coding: utf-8 -*-
"""
Офлайн-обучение (дообучение) CombatObserverNet на реальных срезах из видео/игры (real_combat_dataset.npz).

Загружает записанные через F8/F7 кадры реального Minecraft:
  • vis (N, 8, 48, 48) — 8-канальное мультимасштабное зрение
  • kin (N, 4)         — кинематика камеры и движения
  • tac (N, 6)         — тактические признаки
  • y_strike (N,)      — 1.0 (срез до/в момент удара) или 0.0 (спокойный фон / помехи)

Делает честное разбиение train/val по временным блокам (без утечки соседних кадров),
применяет зеркальную аугментацию (horizontal flip с инверсией aim_vx и стрейфа)
и дообучает реальные веса (без искусственного потолка tanh * 2.2), сохраняя результат
в pvp_combat_personal_v2.pt.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))

from combat_brain import (  # noqa: E402
    STRIKE_THRESHOLD,
    CombatObserverNet,
)

PRETRAINED_PATH = DIR / "pvp_combat_brain.pt"
PERSONAL_PATH = DIR / "pvp_combat_personal_v2.pt"
DATASET_PATH = DIR / "real_combat_dataset.npz"


def load_real_dataset(path: Path = DATASET_PATH) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {path}")
    data = np.load(path)
    return {
        "vis": data["vis"].astype(np.float32),
        "kin": data["kin"].astype(np.float32),
        "tac": data["tac"].astype(np.float32),
        "y_strike": data["y_strike"].astype(np.float32),
    }


def _augment_batch(
    vis: torch.Tensor,
    kin: torch.Tensor,
    tac: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Аугментации для реальных кадров Minecraft:
      • зеркальное отражение по горизонтали (50%) с инверсией aim_vx и стрейфа;
      • мультимасштабный зум (0.82x..1.22x) — учит сеть одинаково стабильно видеть цель
        на разных дистанциях даже при ограниченном числе видео;
      • лёгкая вариация контраста яркости.
    """
    b = vis.shape[0]
    vis = vis.clone()
    kin = kin.clone()
    tac = tac.clone()

    flip = torch.rand(b) < 0.5
    if bool(flip.any()):
        vis[flip] = torch.flip(vis[flip], dims=[3])
        kin[flip, 0] = -kin[flip, 0]   # инверсия aim_vx
        tac[flip, 3] = -tac[flip, 3]   # инверсия стрейфа A/D

    # Случайный зум (имитация разной дистанции до игрока/моба) для 55% кадров батча
    zoom_mask = torch.rand(b) < 0.55
    if bool(zoom_mask.any()):
        idxs = torch.nonzero(zoom_mask, as_tuple=False).squeeze(1)
        scales = 0.82 + 0.40 * torch.rand(len(idxs))  # [0.82 .. 1.22]
        # Построение аффинной сетки (scale < 1 = приблизить, scale > 1 = отдалить)
        theta = torch.zeros(len(idxs), 2, 3, dtype=vis.dtype)
        theta[:, 0, 0] = scales
        theta[:, 1, 1] = scales
        grid = F.affine_grid(theta, vis[idxs].size(), align_corners=False)
        vis[idxs] = F.grid_sample(vis[idxs], grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Лёгкая вариация контраста яркости (каналы 0 и 5)
    scale_lum = 0.90 + 0.20 * torch.rand(b, 1, 1, 1)
    vis[:, 0:1] = vis[:, 0:1] * scale_lum
    vis[:, 5:6] = vis[:, 5:6] * scale_lum
    return vis, kin, tac


def train_on_real_npz(
    dataset_path: Path = DATASET_PATH,
    pretrained_path: Path = PRETRAINED_PATH,
    out_path: Path = PERSONAL_PATH,
    epochs: int = 22,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Обучает CombatObserverNet на реальных срезах из NPZ и сохраняет веса в out_path.
    Возвращает словарь итоговых метрик на отложенной валидации.
    """
    raw = load_real_dataset(dataset_path)
    n_total = len(raw["y_strike"])
    n_pos = int((raw["y_strike"] > 0.5).sum())
    n_neg = n_total - n_pos
    if n_total < 20 or n_pos < 5 or n_neg < 5:
        raise ValueError(
            f"Слишком мало данных для обучения: всего {n_total} кадров (ударов: {n_pos}, фона: {n_neg}). "
            "Запишите хотя бы 10–15 ударов и спокойный фон через F8/F7."
        )

    # Честное блочное разбиение train/val (последние 20% записи уходят в валидацию без утечки соседних кадров)
    split = max(10, min(n_total - 6, int(n_total * 0.80)))
    # Если в хвосте нет обоих классов, делаем стратифицированное разбиение по блокам из 5 кадров
    y_all = raw["y_strike"]
    if (y_all[split:] > 0.5).sum() < 2 or (y_all[split:] <= 0.5).sum() < 2:
        block = 5
        idx_tr, idx_va = [], []
        for s in range(0, n_total, block):
            chunk = list(range(s, min(n_total, s + block)))
            if (s // block) % 5 == 4:
                idx_va.extend(chunk)
            else:
                idx_tr.extend(chunk)
        tr_idx = np.array(idx_tr, dtype=np.int64)
        va_idx = np.array(idx_va, dtype=np.int64)
    else:
        tr_idx = np.arange(0, split, dtype=np.int64)
        va_idx = np.arange(split, n_total, dtype=np.int64)

    def _slice(idxs: np.ndarray) -> Dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v[idxs]) for k, v in raw.items()}

    tr = _slice(tr_idx)
    va = _slice(va_idx)

    model = CombatObserverNet()
    if pretrained_path.exists():
        try:
            ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(pretrained_path, map_location="cpu")
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            try:
                model.load_state_dict(ckpt["model_state"], strict=True)
            except Exception:
                pass

    # Размораживаем все слои с аккуратным дифференцированным lr (без потолка tanh*2.2!)
    for p in model.parameters():
        p.requires_grad = True
    # В режиме обучения на видео (где кликов мыши могло не быть в реальном времени)
    # обнуляем online_adapter, чтобы вся адаптация легла в полноценные головы и признаки!
    with torch.no_grad():
        model.online_adapter.weight.zero_()

    backbone_params = list(model.stem.parameters()) + list(model.conv_body.parameters())
    head_params = (
        list(model.vis_fc.parameters())
        + list(model.embed_proj.parameters())
        + list(model.entity_head.parameters())
        + list(model.reach_head.parameters())
        + list(model.tac_net.parameters())
        + list(model.timing_head.parameters())
    )
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2.5e-4, "weight_decay": 2e-4},
            {"params": head_params, "lr": 1.2e-3, "weight_decay": 3e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tr_pos = float((tr["y_strike"] > 0.5).sum().item())
    tr_neg = float((tr["y_strike"] <= 0.5).sum().item())
    pos_weight = torch.tensor([min(3.5, max(0.5, tr_neg / max(tr_pos, 1.0)))], dtype=torch.float32)

    if verbose:
        print(
            f"Обучение на реальном NPZ: {n_total} кадров (ударов: {n_pos}, фона: {n_neg}) | "
            f"train={len(tr_idx)}, val={len(va_idx)}, pos_weight={float(pos_weight[0]):.2f}",
            flush=True,
        )

    batch_size = min(64, max(16, len(tr_idx) // 4))
    best_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, float] = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_idx))
        for i in range(0, len(tr_idx), batch_size):
            idx = perm[i : i + batch_size]
            vis_b, kin_b, tac_b = _augment_batch(tr["vis"][idx], tr["kin"][idx], tr["tac"][idx])
            y_b = tr["y_strike"][idx]

            opt.zero_grad()
            out = model(vis_b, kin_b, tac_b)
            # Учим визуальные головы (entity и reach) + итоговый p_strike напрямую по реальным кадрам!
            l_ent = F.binary_cross_entropy_with_logits(out["entity_logit"], y_b, pos_weight=pos_weight)
            l_reach = F.binary_cross_entropy_with_logits(out["reach_logit"], y_b, pos_weight=pos_weight)
            p_tgt = out["p_target"].clamp(1e-5, 1.0 - 1e-5)
            w_sample = torch.where(y_b > 0.5, pos_weight[0], torch.ones_like(y_b))
            l_tgt = (F.binary_cross_entropy(p_tgt, y_b, reduction="none") * w_sample).mean()
            loss = l_ent * 0.9 + l_reach * 1.1 + l_tgt * 1.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(va["vis"], va["kin"], va["tac"])
            # На видео (где меч всегда условно готов) проверяем по p_target и p_strike
            probs = vo["p_target"]
            preds = probs >= STRIKE_THRESHOLD
            yv = va["y_strike"] > 0.5
            tp = float((preds & yv).sum().item())
            fp = float((preds & (~yv)).sum().item())
            fn = float(((~preds) & yv).sum().item())
            prec = tp / max(tp + fp, 1.0)
            rec = tp / max(tp + fn, 1.0)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-6)
            fa_rate = fp / max(float((~yv).sum().item()), 1.0)

        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "n_total": float(n_total),
                "n_pos": float(n_pos),
                "n_neg": float(n_neg),
                "precision": prec * 100.0,
                "recall": rec * 100.0,
                "f1": f1 * 100.0,
                "false_alarm": fa_rate * 100.0,
            }

        if verbose and ep in (1, 5, 10, 16, epochs):
            print(
                f"  Эпоха {ep:2d}/{epochs} | точн.={prec*100:.1f}% полн.={rec*100:.1f}% "
                f"F1={f1*100:.1f}% | ложные на фоне={fa_rate*100:.1f}%",
                flush=True,
            )

    if best_state is not None:
        tmp = out_path.with_suffix(".pt.tmp")
        torch.save({"model_state": best_state, "arch": "factored_v2", "trained_on_real_npz": True}, tmp)
        os.replace(tmp, out_path)

    if verbose:
        print(
            f"Готово за {time.perf_counter() - t0:.1f} с! Сохранено: {out_path} | "
            f"лучший F1={best_metrics.get('f1', 0.0):.1f}% (ложные на фоне {best_metrics.get('false_alarm', 0.0):.1f}%)",
            flush=True,
        )
    return best_metrics


def main() -> None:
    epochs = int(os.environ.get("PVP_REAL_EPOCHS", "22"))
    if not DATASET_PATH.exists():
        print(
            f"Файл датасета ещё не создан: {DATASET_PATH}\n"
            "Сначала запишите кадры в passive_observer_app.py:\n"
            "  1) Переключитесь на «Живой экран (Minecraft)»\n"
            "  2) Нажмите «Запись NPZ (F8)» или клавишу F8\n"
            "  3) Смотрите видео/играйте и жмите Ё (`) или боковую кнопку мыши на каждом ударе\n"
            "  4) Нажмите F8 для паузы или сразу «Обучить на NPZ» в окне.",
            flush=True,
        )
        sys.exit(1)
    train_on_real_npz(epochs=epochs, verbose=True)


if __name__ == "__main__":
    main()
