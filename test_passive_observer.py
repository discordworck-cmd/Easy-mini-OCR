# -*- coding: utf-8 -*-
"""Автотесты passive_pvp_observer: различение целей, честность архитектуры, правила очков, онлайн-обучение."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path

import numpy as np
import torch

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))

import combat_brain as cb  # noqa: E402
import passive_observer_app as app_mod  # noqa: E402


def _load_net() -> cb.CombatObserverNet:
    state = app_mod.load_checkpoint_state(app_mod.PRETRAINED_PATH)
    assert state is not None, "pvp_combat_brain.pt не найден — запусти pretrain_combat.py"
    net = cb.CombatObserverNet()
    assert app_mod.try_load_state(net, state), "Веса несовместимы с текущей архитектурой — переобучи pretrain_combat.py"
    net.eval()
    return net


def _predict(net, wide, prev=None, cd_sec=1.0, dt=0.033):
    vis, kin = cb.extract_vision_features(wide, prev if prev is not None else wide, dt=dt)
    ready = float(cd_sec >= cb.SWORD_COOLDOWN_SEC * cb.COOLDOWN_READY_RATIO)
    tac = np.array([ready, min(cd_sec / cb.SWORD_COOLDOWN_SEC, 1.5), 1.0, 0.0, 0.0, float(cd_sec < 0.24)], dtype=np.float32)
    with torch.no_grad():
        out = net(torch.from_numpy(vis[None]), torch.from_numpy(kin[None]), torch.from_numpy(tac[None]))
    return {k: (v[0].numpy() if v.ndim > 1 else float(v[0])) for k, v in out.items()}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-9)


def test_architecture_is_not_gameable_by_cooldown():
    """Визуальная уверенность не зависит от кулдауна/клавиш: сеть не может «проснуться» по ритму кликов."""
    net = cb.CombatObserverNet().eval()
    wide, _ = cb.render_3d_combat_scene(2.8, 0.0, 0.0, mob_kind="zombie", size=cb.SIM_WIDE_SIZE, bg_seed=3)
    a = _predict(net, wide, cd_sec=0.05)
    b = _predict(net, wide, cd_sec=1.2)
    assert a["p_entity"] == b["p_entity"] and a["p_reach"] == b["p_reach"]
    assert np.allclose(a["bbox"], b["bbox"])
    assert abs(a["p_target"] - b["p_target"]) < 1e-9


def test_capture_sizes_scale_with_resolution():
    for (w, h) in ((1366, 768), (1920, 1080), (2560, 1440), (3840, 2160)):
        wide, fov = cb.get_screen_capture_sizes(w, h)
        assert fov * 2 == wide and 320 <= wide <= 1152
    assert cb.get_screen_capture_sizes(1920, 1080)[0] > cb.get_screen_capture_sizes(1366, 768)[0]


def test_ground_truth_bbox_matches_render():
    """Истинный хитбокс совпадает с отрисованным мобом: центр рамки лежит на пикселях моба, а не фона."""
    for kind in cb.MOB_ARCHETYPES:
        wide, bbox = cb.render_3d_combat_scene(2.6, 0.0, 0.0, mob_kind=kind, size=cb.SIM_WIDE_SIZE, bg_seed=11, biome=0)
        assert bbox is not None
        empty, _ = cb.render_3d_combat_scene(40.0, 0.0, 0.0, size=cb.SIM_WIDE_SIZE, bg_seed=11, biome=0)
        s = cb.SIM_WIDE_SIZE
        x1, y1, x2, y2 = (int(bbox[0] * s), int(bbox[1] * s), int(bbox[2] * s), int(bbox[3] * s))
        changed = (np.abs(wide[y1:y2, x1:x2].astype(int) - empty[y1:y2, x1:x2].astype(int)).sum(axis=2) > 24).mean()
        outside = wide.copy()
        outside[y1:y2, x1:x2] = empty[y1:y2, x1:x2]
        leak = (np.abs(outside.astype(int) - empty.astype(int)).sum(axis=2) > 24).mean()
        assert changed > 0.15, f"{kind}: хитбокс не совпадает с телом ({changed:.2f})"
        assert leak < 0.01, f"{kind}: моб выходит за хитбокс ({leak:.3f})"


def test_discriminates_every_mob_and_rejects_hard_negatives():
    """Все 8 типов мобов (в т.ч. красная вспышка урона) находятся, Луна/цветы/деревья/колонны — отвергаются."""
    net = _load_net()
    rng = np.random.default_rng(4242)
    miss, falsea = {}, {}
    for kind in cb.MOB_ARCHETYPES:
        hits = tot = 0
        for _ in range(24):
            dist = float(rng.uniform(1.6, 6.5))
            biome = int(rng.integers(0, 4))
            hurt = bool(rng.random() < 0.3)
            wide, bbox = cb.render_3d_combat_scene(
                dist, float(rng.normal(0, 0.2)), float(rng.normal(0, 0.12)), mob_kind=kind, hurt_flash=hurt,
                size=cb.SIM_WIDE_SIZE, biome=biome, bg_seed=int(rng.integers(1, 400)),
            )
            if bbox is None:
                continue
            tot += 1
            hits += _predict(net, wide)["p_entity"] >= 0.5
        miss[kind] = hits / max(tot, 1)
    for d in cb.DISTRACTORS:
        fa = tot = 0
        for _ in range(24):
            biome = 1 if d == "moon" else int(rng.integers(0, 4))
            wide, _ = cb.render_3d_combat_scene(
                40.0, float(rng.normal(0, 0.2)), float(rng.normal(0, 0.1)), size=cb.SIM_WIDE_SIZE, biome=biome,
                bg_seed=int(rng.integers(1, 400)), distractor=d, draw_crosshair=bool(rng.random() < 0.5),
            )
            tot += 1
            fa += _predict(net, wide)["p_entity"] >= 0.5
        falsea[d] = fa / tot
    for k, v in miss.items():
        assert v >= 0.88, f"Моб {k} найден только в {v * 100:.0f}% кадров: {miss}"
    for k, v in falsea.items():
        assert v <= 0.12, f"Помеха {k} ложно принята за моба в {v * 100:.0f}% кадров: {falsea}"


def test_hitbox_and_strike_decision():
    """Нейро-хитбокс близок к истине, а удар — только когда моб под прицелом, в радиусе и меч готов."""
    net = _load_net()
    ious = []
    for kind in ("zombie", "skeleton", "creeper", "spider", "enderman", "sheep", "player"):
        wide, bbox = cb.render_3d_combat_scene(2.6, 0.0, 0.0, mob_kind=kind, size=cb.SIM_WIDE_SIZE, bg_seed=21)
        p = _predict(net, wide)
        ious.append(_iou(p["bbox"], bbox))
    assert float(np.mean(ious)) > 0.45, f"IoU хитбокса слишком мал: {np.round(ious, 2)}"

    close, _ = cb.render_3d_combat_scene(2.5, 0.0, 0.0, mob_kind="zombie", size=cb.SIM_WIDE_SIZE, bg_seed=5)
    far, _ = cb.render_3d_combat_scene(6.5, 0.0, 0.0, mob_kind="zombie", size=cb.SIM_WIDE_SIZE, bg_seed=5)
    aside, _ = cb.render_3d_combat_scene(2.5, 0.7, 0.0, mob_kind="zombie", size=cb.SIM_WIDE_SIZE, bg_seed=5)
    ok = _predict(net, close, cd_sec=1.0)
    cd = _predict(net, close, cd_sec=0.1)
    assert ok["p_strike"] >= cb.STRIKE_THRESHOLD, f"Моб в упор под прицелом, меч готов: p_strike={ok['p_strike']:.2f}"
    assert cd["p_strike"] < cb.STRIKE_THRESHOLD, "На перезарядке меча сигнал «УДАР» недопустим"
    assert cd["p_target"] >= 0.5, "Цель должна оставаться видимой и на перезарядке"
    assert _predict(net, far)["p_strike"] < cb.STRIKE_THRESHOLD, "Моб далеко — удара быть не должно"
    assert _predict(net, aside)["p_strike"] < cb.STRIKE_THRESHOLD, "Моб сбоку от прицела — удара быть не должно"


def test_moon_dead_centre_is_not_a_target():
    net = _load_net()
    for seed in (1, 2, 3, 4):
        wide, _ = cb.render_3d_combat_scene(40.0, 0.0, -0.15, size=cb.SIM_WIDE_SIZE, biome=1, bg_seed=seed * 7, distractor="moon")
        p = _predict(net, wide)
        assert p["p_strike"] < cb.STRIKE_THRESHOLD and p["p_entity"] < 0.5, f"Луна принята за цель: {p['p_entity']:.2f}"


def _fresh_app():
    root = tk.Tk()
    root.withdraw()
    return root, app_mod.PassivePvPObserverApp(root)


def test_scoring_rules_reward_only_early_signal():
    """+3 только если сигнал горел заранее; клик без предварительного сигнала очков не даёт."""
    root, app = _fresh_app()
    try:
        app.anchors = cb.generate_combat_pretrain_data(24, seed=5)
        app.pending_pred = None
        app.score = 0
        app.arena_click_queued = True
        app._tick()
        assert app.score == 0, "Клик без заранее горевшего сигнала не должен давать очки"

        vis = np.zeros((8, 48, 48), np.float32)
        kin = np.zeros(4, np.float32)
        tac = np.zeros(6, np.float32)
        import time as _t
        app.last_player_click_t = _t.perf_counter() - 2.0
        app.pending_pred = {"t": _t.perf_counter() - 0.20, "vis": vis, "kin": kin, "tac": tac, "p_target": 0.9}
        app.arena_click_queued = True
        app._tick()
        assert app.score == app_mod.HIT_REWARD_POINTS and app.hits_predicted == 1

        # сигнал, открытый менее MIN_LEAD_SEC назад, — очков нет
        app.score, app.hits_predicted = 0, 0
        app.last_player_click_t = _t.perf_counter() - 2.0
        app.pending_pred = {"t": _t.perf_counter() - 0.01, "vis": vis, "kin": kin, "tac": tac, "p_target": 0.9}
        app.arena_click_queued = True
        app._tick()
        assert app.score == 0, "Срабатывание одновременно с кликом не должно приносить очки"
    finally:
        app.overlay.destroy()
        root.destroy()


def test_online_adaptation_lowers_confidence_on_failures_and_resets():
    """Серия фальстартов реально снижает уверенность на ложном объекте (без потолка tanh*2.2), а сброс всё возвращает."""
    root, app = _fresh_app()
    try:
        # Для детерминированного теста на синтетическом зомби грузим базовую модель (а не персональные веса пользователя)
        app_mod.try_load_state(app.model, app_mod.load_checkpoint_state(app_mod.PRETRAINED_PATH))
        app.model.eval()
        app.anchors = cb.generate_combat_pretrain_data(48, seed=9)
        base = {k: v.clone() for k, v in app.model.state_dict().items()}
        wide, _ = cb.render_3d_combat_scene(2.4, 0.0, 0.0, mob_kind="zombie", size=cb.SIM_WIDE_SIZE, bg_seed=8)
        vis, kin = cb.extract_vision_features(wide, wide)
        tac = np.array([1.0, 1.4, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        with torch.no_grad():
            p_before = float(app.model(torch.from_numpy(vis[None]), torch.from_numpy(kin[None]), torch.from_numpy(tac[None]))["p_strike"][0])
        assert p_before > 0.5, f"Ожидалась высокая исходная уверенность, получено {p_before:.3f}"

        # Эмулируем серию фальстартов (y=0.0, weight=1.0) на этом объекте
        for _ in range(12):
            app._add_replay(vis, kin, tac, 0.0, 1.0, -1)
        for _ in range(15):
            app._online_learn_step(force=True)

        with torch.no_grad():
            p_after = float(app.model(torch.from_numpy(vis[None]), torch.from_numpy(kin[None]), torch.from_numpy(tac[None]))["p_strike"][0])
        assert p_after < p_before - 0.25, f"После серии фальстартов уверенность должна заметно падать: было {p_before:.3f}, стало {p_after:.3f}"

        sd = app.model.state_dict()
        changed = [k for k in sd if not torch.equal(sd[k], base[k])]
        assert changed and all(k.startswith(("online_adapter", "entity_head", "reach_head", "combo_head")) for k in changed), changed

        app.reset_brain()
        assert len(app.replay) == 0 and app.score == 0
    finally:
        app.overlay.destroy()
        root.destroy()


def test_npz_recorder_and_real_training_pipeline():
    """Проверка записи NPZ (F8 пауза/старт, F7 срез до удара, F9 отмена) и офлайн-обучения train_from_real_npz."""
    import tempfile
    from collections import deque
    from train_from_real_npz import train_on_real_npz

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        npz_path = tmp_dir / "test_real.npz"
        out_pt = tmp_dir / "test_out.pt"

        rec = app_mod.RealDatasetRecorder(npz_path)
        assert not rec.recording and rec.n_total == 0

        # Пока на паузе — кадры не записываются
        dummy_v = np.zeros((8, 48, 48), dtype=np.float32)
        dummy_k = np.zeros(4, dtype=np.float32)
        dummy_t = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        rec.push_frame(1.0, dummy_v, dummy_k, dummy_t)
        rec.push_frame(2.0, dummy_v, dummy_k, dummy_t)
        assert rec.n_total == 0, "На паузе запись должна молчать"

        # Включаем запись (F8) и подаём спокойный фон
        assert rec.toggle(10.0) is True
        mob_w, _ = cb.render_3d_combat_scene(2.4, 0.0, 0.0, mob_kind="creeper", size=cb.SIM_WIDE_SIZE, bg_seed=3)
        bg_w, _ = cb.render_3d_combat_scene(40.0, 0.0, 0.0, size=cb.SIM_WIDE_SIZE, bg_seed=3, distractor="flower")
        v_mob, k_mob = cb.extract_vision_features(mob_w, mob_w)
        v_bg, k_bg = cb.extract_vision_features(bg_w, bg_w)

        t = 10.0
        for _ in range(18):
            t += 0.45
            rec.push_frame(t, v_bg, k_bg, dummy_t)
        assert rec.n_neg >= 10, f"Спокойные кадры должны копиться, сейчас {rec.n_neg}"

        # Метка удара (F7): берёт срез 60..340 мс ДО нажатия и не путает с негативами
        recent = deque([
            (t + 0.05, v_mob, k_mob, dummy_t),
            (t + 0.15, v_mob, k_mob, dummy_t),
            (t + 0.25, v_mob, k_mob, dummy_t),
        ], maxlen=30)
        for step in range(5):
            added = rec.mark_strike(t + 0.32 + step * 0.01, recent)
            assert added >= 1
        pos_before_undo = rec.n_pos
        removed = rec.undo_last_mark()
        assert removed >= 1 and rec.n_pos == pos_before_undo - removed

        # Выключаем запись (F8 = пауза) и сохраняем
        assert rec.toggle(t + 1.0) is False
        rec.save(async_mode=False)
        assert npz_path.exists()

        # Проверяем перезагрузку NPZ и полный цикл обучения train_on_real_npz
        rec2 = app_mod.RealDatasetRecorder(npz_path)
        assert rec2.n_pos == rec.n_pos and rec2.n_neg == rec.n_neg

        metrics = train_on_real_npz(npz_path, app_mod.PRETRAINED_PATH, out_pt, epochs=4, verbose=False)
        assert out_pt.exists(), "Обученные на NPZ веса должны сохраниться"
        assert metrics["n_pos"] == rec.n_pos and metrics["n_neg"] == rec.n_neg


def test_app_ticks_and_overlay_render():
    root, app = _fresh_app()
    try:
        for _ in range(6):
            app._tick()
        overlay = app_mod.ScreenTargetOverlay(root)
        overlay.set_box(480)
        overlay.show()
        st = {"p_entity": 0.9, "p_reach": 0.8, "p_target": 0.72, "p_timing": 0.9, "p_strike": 0.65}
        stats = {"score": 3, "hits": 1, "missed": 0, "false": 0}
        overlay.render((0.3, 0.2, 0.6, 0.8), st, True, "hit", 0.8, stats, False)
        overlay.render(None, st, False, None, 0.0, stats, False, flank_alert=("left", 0.12, 0.5, 0.7))
        overlay.render(None, st, False, None, 0.0, stats, True)
        overlay.destroy()
    finally:
        app.overlay.destroy()
        root.destroy()


def test_panoramic_flank_radar():
    """Панорамный радар замечает движение цели ЗА пределами центрального квадрата (слева/справа)."""
    h, w = 270, 480
    bg = np.full((h, w, 3), (70, 110, 60), dtype=np.uint8)
    bg[:120, :] = (120, 165, 210)
    curr = bg.copy()
    # Рисуем движущегося игрока далеко слева (вне центрального квадрата [0.32..0.68])
    curr[70:190, 25:70] = (210, 60, 50)
    inner = (0.32, 0.19, 0.68, 0.81)
    alert = app_mod.detect_panoramic_flank_target(curr, bg, inner, dt=0.033)
    assert alert is not None and alert[0] == "left", f"Ожидалось предупреждение слева, получено {alert}"

    # Неподвижный экран не должен давать ложных предупреждений
    assert app_mod.detect_panoramic_flank_target(bg, bg, inner, dt=0.033) is None


if __name__ == "__main__":
    test_architecture_is_not_gameable_by_cooldown()
    test_capture_sizes_scale_with_resolution()
    test_ground_truth_bbox_matches_render()
    test_discriminates_every_mob_and_rejects_hard_negatives()
    test_hitbox_and_strike_decision()
    test_moon_dead_centre_is_not_a_target()
    test_scoring_rules_reward_only_early_signal()
    test_online_adaptation_lowers_confidence_on_failures_and_resets()
    test_npz_recorder_and_real_training_pipeline()
    test_app_ticks_and_overlay_render()
    test_panoramic_flank_radar()
    print("ALL_TESTS_PASSED")
