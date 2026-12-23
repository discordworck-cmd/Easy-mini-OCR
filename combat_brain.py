# -*- coding: utf-8 -*-
"""
Ядро пассивного боевого наблюдателя без эвристических костылей (End-to-End Multi-Scale Vision).

Архитектура:
  1. Проективно-корректный мультимасштабный захват (пропорционально высоте экрана H_screen):
     • Широкое поле (Wide, ~0.62 * H_screen) — видит моба в полный рост на реальной дистанции 1.6..7.5 блоков
       в любом разрешении (768p / 1080p / 1440p / 4K), а также горизонт, землю, небо и подходящие цели.
     • Центральная фовеа (Fovea, ровно 1/2 от Wide вокруг перекрестия) — точное попадание прицела в хитбокс
       и микротекстура (камуфляж крипера, рёбра скелета, глаза паука/эндермена, швы брони).

  2. 8 физических визуальных каналов (8, 48, 48) без жёстких цветовых порогов:
     • [0] Фовеа: локально нормированная яркость (инвариантна к ночи, пещерам и дневному свету)
     • [1] Фовеа: цветовой оппонент R - G
     • [2] Фовеа: цветовой оппонент B - (R + G)/2
     • [3] Фовеа: высокочастотная текстурная/градиентная энергия (считается ДО сжатия в 48x48)
     • [4] Фовеа: остаточное движение / 3D-параллакс после компенсации поворота камеры
     • [5] Широкое поле: нормированная яркость окружения
     • [6] Широкое поле: структурные контуры сцены
     • [7] Широкое поле: остаточное движение / параллакс по всей сцене

  3. Факторизованная нейросеть CombatObserverNet (невозможно «читерить» по ритму кулдауна!):
     • Визуальная ветка (CoordConv CNN) НЕ получает информацию о кулдауне меча или клавишах игрока
       и предсказывает:
         - p_entity: есть ли в кадре реальная боевая цель (а не Луна, цветок, дерево или стена)
         - p_reach:  находится ли цель на линии прицела и в радиусе удара (<= 3.12 бл. или влетит за 180 мс)
         - bbox:     (x1, y1, x2, y2) — нейросетевой хитбокс цели в координатах широкого окна [0..1]
         - z_vis:    L2-нормированный 64-мерный визуальный эмбеддинг для мягкой прототипной адаптации
     • Тактическая ветка оценивает готовность удара p_timing (кулдаун, движение) и приём комбо.
     • Итоговая вероятность удара: p_strike = p_entity * p_reach * p_timing.
       Визуальная уверенность цели (p_entity и p_target = p_entity * p_reach) НЕ падает при клике ЛКМ
       и НЕ слепнет при красной вспышке урона (hurt-flash)!
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EYE_SIZE = 48
CANON_SIZE = 96          # каноническое промежуточное разрешение (2x2 пулинг -> 48x48 с сохранением текстуры)
VIS_CHANNELS = 8
EMBED_DIM = 64
KIN_DIM = 4              # [aim_vx, aim_vy, fovea_motion, wide_motion] — чисто визуальная кинематика без кулдауна!
TACTICAL_DIM = 6         # [cd_ready, cd_ratio, w_key, strafe_ad, jump_key, hurt_or_recent_swing]

# Единые физические константы Minecraft 1.9+ PvP
SWORD_COOLDOWN_SEC = 0.62
COOLDOWN_READY_RATIO = 0.90
REACH_BLOCKS = 3.12
STRIKE_LEAD_WINDOW_SEC = 0.18
PRED_MATCH_WINDOW_SEC = 0.34   # честное окно упреждения (не позволяет фармить очки на следующем замахе)
STRIKE_THRESHOLD = 0.64
ENTITY_VIS_THRESHOLD = 0.48    # порог отображения нейросетевого хитбокса цели
REF_DT = 0.033
WIDE_SCREEN_FRAC = 0.62        # размер широкого окна как доля высоты экрана (проективно инвариантно!)
SIM_WIDE_SIZE = 192            # размер широкого рендера в симуляции и 3D-полигоне (фовеа = 96x96)
FOCAL_RATIO = 0.96             # фокусное расстояние камеры в долях широкого окна (~75-80° FOV Minecraft)

# Предвычисленные таблицы без аллокаций в цикле
_NOISE_LUT = np.random.default_rng(2026).integers(-18, 19, size=(256, 256, 3), dtype=np.int16)
_CHECKER_LUT = (((np.arange(256)[:, None] // 3) + (np.arange(256)[None, :] // 3)) % 2).astype(np.int16)


def get_screen_capture_sizes(screen_w: int, screen_h: int) -> Tuple[int, int]:
    """
    Возвращает (wide_size, fovea_size) в физических пикселях пропорционально высоте экрана,
    чтобы угловой размер моба на 3 блоках был одинаковым на 768p, 1080p, 1440p и 4K.
    """
    raw_wide = int(round(min(screen_h * WIDE_SCREEN_FRAC, screen_w * 0.55)))
    wide_size = max(320, min(1152, (raw_wide // 4) * 4))
    fovea_size = wide_size // 2
    return wide_size, fovea_size


def _resize_to_96(rgb: np.ndarray) -> np.ndarray:
    """Быстрое сжатие произвольного квадратного RGB uint8 (H, W, 3) -> float32 (96, 96, 3) в [0, 1]."""
    h, w = rgb.shape[:2]
    if h == CANON_SIZE and w == CANON_SIZE:
        return rgb.astype(np.float32) * (1.0 / 255.0)
    if h % CANON_SIZE == 0 and w % CANON_SIZE == 0:
        bh, bw = h // CANON_SIZE, w // CANON_SIZE
        return (
            rgb.reshape(CANON_SIZE, bh, CANON_SIZE, bw, 3)
            .mean(axis=(1, 3), dtype=np.float32)
            * (1.0 / 255.0)
        )
    # Быстрое двухпроходное блочное усреднение через индексацию сетки 192x192 -> 2x2 пулинг (антиалиасинг за ~0.08 мс)
    idx_y = np.linspace(0, h - 1, CANON_SIZE * 2, dtype=np.int32)
    idx_x = np.linspace(0, w - 1, CANON_SIZE * 2, dtype=np.int32)
    sub = rgb[np.ix_(idx_y, idx_x)]
    return (
        sub.reshape(CANON_SIZE, 2, CANON_SIZE, 2, 3)
        .mean(axis=(1, 3), dtype=np.float32)
        * (1.0 / 255.0)
    )


def _pool_96_to_48(arr96: np.ndarray) -> np.ndarray:
    """Усреднение 2x2: (96, 96, ...) -> (48, 48, ...)."""
    if arr96.ndim == 2:
        return arr96.reshape(EYE_SIZE, 2, EYE_SIZE, 2).mean(axis=(1, 3))
    c = arr96.shape[2]
    return arr96.reshape(EYE_SIZE, 2, EYE_SIZE, 2, c).mean(axis=(1, 3))


def _estimate_shift_96(gray_curr: np.ndarray, gray_prev: np.ndarray, max_shift: int = 6) -> Tuple[int, int]:
    """
    Оценивает глобальный сдвиг фона (dx, dy) в пикселях сетки 96x96 по краевым полосам
    для компенсации вращения камеры игрока.
    """
    prof_xc = np.concatenate([gray_curr[:14, :], gray_curr[-14:, :]], axis=0).mean(axis=0)
    prof_xp = np.concatenate([gray_prev[:14, :], gray_prev[-14:, :]], axis=0).mean(axis=0)
    prof_yc = np.concatenate([gray_curr[:, :14], gray_curr[:, -14:]], axis=1).mean(axis=1)
    prof_yp = np.concatenate([gray_prev[:, :14], gray_prev[:, -14:]], axis=1).mean(axis=1)

    def _best_1d(c1: np.ndarray, p1: np.ndarray) -> int:
        cz = c1 - c1.mean()
        pz = p1 - p1.mean()
        if float(np.dot(cz, cz) * np.dot(pz, pz)) < 1e-7:
            return 0
        best_s, best_v = 0, -1e12
        n = len(cz)
        for s in range(-max_shift, max_shift + 1):
            if s < 0:
                v = float(np.dot(cz[:s], pz[-s:])) / (n + s)
            elif s > 0:
                v = float(np.dot(cz[s:], pz[:-s])) / (n - s)
            else:
                v = float(np.dot(cz, pz)) / n
            if v > best_v:
                best_v = v
                best_s = s
        return best_s

    dx = _best_1d(prof_xc, prof_xp)
    dy = _best_1d(prof_yc, prof_yp)
    return dx, dy


def _compensated_diff_96(rgb_curr: np.ndarray, rgb_prev: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """
    Считает остаточное движение |curr - shift(prev, dx, dy)| на сетке 96x96.
    Статичные объекты (цветы, блоки, деревья, Луна) при повороте камеры гасятся,
    а близкие 3D-цели (параллакс!) и шагающие мобы выделяются чётко.
    """
    aligned = np.empty_like(rgb_prev)
    # Сдвигаем prev на (dx, dy) с повторением граничных пикселей
    if dy > 0:
        src_y = slice(0, 96 - dy)
        dst_y = slice(dy, 96)
        aligned[:dy, :] = rgb_prev[0:1, :]
    elif dy < 0:
        src_y = slice(-dy, 96)
        dst_y = slice(0, 96 + dy)
        aligned[96 + dy :, :] = rgb_prev[-1:, :]
    else:
        src_y = dst_y = slice(0, 96)

    tmp = aligned.copy()
    tmp[dst_y, :] = rgb_prev[src_y, :]

    if dx > 0:
        aligned[:, :dx] = tmp[:, 0:1]
        aligned[:, dx:] = tmp[:, : 96 - dx]
    elif dx < 0:
        aligned[:, 96 + dx :] = tmp[:, -1:]
        aligned[:, : 96 + dx] = tmp[:, -dx:]
    else:
        aligned = tmp

    diff = np.abs(rgb_curr - aligned).mean(axis=2)
    # Вычитаем остаточный медианный шум интерполяции
    bg_med = float(np.median(diff[::4, ::4]))
    return np.clip(diff - bg_med * 0.85, 0.0, 1.0)


def _subpixel_gradient_48(rgb96: np.ndarray) -> np.ndarray:
    """
    Высокочастотная текстурная и контурная энергия, вычисленная на 96x96 ДО пулинга в 48x48.
    Сохраняет микротекстуру крипера, костей скелета, глаз паука и швов брони.
    """
    gx = np.zeros((CANON_SIZE, CANON_SIZE), dtype=np.float32)
    gy = np.zeros((CANON_SIZE, CANON_SIZE), dtype=np.float32)
    gx[:, :-1] = np.abs(rgb96[:, 1:, :] - rgb96[:, :-1, :]).mean(axis=2)
    gy[:-1, :] = np.abs(rgb96[1:, :, :] - rgb96[:-1, :, :]).mean(axis=2)
    grad96 = np.clip((gx + gy) * 2.8, 0.0, 1.5)
    return _pool_96_to_48(grad96)


def extract_vision_features(
    wide_curr: np.ndarray,
    wide_prev: Optional[np.ndarray] = None,
    dt: float = REF_DT,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Извлекает мультимасштабный визуальный тензор (8, 48, 48) и кинематический вектор (4,)
    напрямую из широкого кадра wide_curr (H, W, 3) uint8 и его центрального ядра (H/2, W/2, 3).

    Возвращает:
      vis_8ch: float32 (8, 48, 48)
      kin_4d:  float32 (4,) = [aim_vx, aim_vy, fovea_mot_energy, wide_mot_energy]
    """
    safe_dt = float(np.clip(dt, 0.010, 0.250))
    dt_scale = float(np.clip(REF_DT / safe_dt, 0.35, 2.8))

    h, w = wide_curr.shape[:2]
    q_y, q_x = h // 4, w // 4
    fov_curr_raw = wide_curr[q_y : q_y + h // 2, q_x : q_x + w // 2]

    wide96 = _resize_to_96(wide_curr)
    fov96 = _resize_to_96(fov_curr_raw)

    wide48 = _pool_96_to_48(wide96)
    fov48 = _pool_96_to_48(fov96)

    # Освещённо-инвариантная яркость и цветовые оппоненты фовеи
    lum_f = 0.299 * fov48[:, :, 0] + 0.587 * fov48[:, :, 1] + 0.114 * fov48[:, :, 2]
    lum_w = 0.299 * wide48[:, :, 0] + 0.587 * wide48[:, :, 1] + 0.114 * wide48[:, :, 2]

    # Нормируем яркость относительно статистики широкого окружения (работает и ночью, и в пещере, и днём!)
    bg_mean = float(lum_w.mean())
    bg_std = float(lum_w.std()) + 0.07
    ch0_fov_lum = np.clip((lum_f - bg_mean) / bg_std, -3.0, 3.0) * 0.33
    ch5_wide_lum = np.clip((lum_w - bg_mean) / bg_std, -3.0, 3.0) * 0.33

    # Цветовые оппоненты (центрированные относительно фона, чтобы не зависеть от оттенка биома/факела)
    rg_w = wide48[:, :, 0] - wide48[:, :, 1]
    by_w = wide48[:, :, 2] - 0.5 * (wide48[:, :, 0] + wide48[:, :, 1])
    rg_f = (fov48[:, :, 0] - fov48[:, :, 1]) - float(rg_w.mean())
    by_f = (fov48[:, :, 2] - 0.5 * (fov48[:, :, 0] + fov48[:, :, 1])) - float(by_w.mean())
    ch1_rg = np.clip(rg_f * 2.2, -1.5, 1.5)
    ch2_by = np.clip(by_f * 2.2, -1.5, 1.5)

    # Субпиксельная текстура и структура
    ch3_fov_tex = _subpixel_gradient_48(fov96)
    ch6_wide_tex = _subpixel_gradient_48(wide96)

    # Компенсация вращения камеры и расчёт остаточного 3D-параллакса / движения цели
    if wide_prev is not None and wide_prev.shape == wide_curr.shape:
        wide96_p = _resize_to_96(wide_prev)
        fov96_p = _resize_to_96(wide_prev[q_y : q_y + h // 2, q_x : q_x + w // 2])
        gray_wc = 0.299 * wide96[:, :, 0] + 0.587 * wide96[:, :, 1] + 0.114 * wide96[:, :, 2]
        gray_wp = 0.299 * wide96_p[:, :, 0] + 0.587 * wide96_p[:, :, 1] + 0.114 * wide96_p[:, :, 2]
        dx_w, dy_w = _estimate_shift_96(gray_wc, gray_wp, max_shift=6)
        # В фовее масштаб в 2 раза крупнее -> сдвиг камеры в 2 раза больше
        dx_f = int(np.clip(dx_w * 2, -12, 12))
        dy_f = int(np.clip(dy_w * 2, -12, 12))

        mot_w96 = _compensated_diff_96(wide96, wide96_p, dx_w, dy_w)
        mot_f96 = _compensated_diff_96(fov96, fov96_p, dx_f, dy_f)
        ch4_fov_mot = np.clip(_pool_96_to_48(mot_f96) * 4.5 * dt_scale, 0.0, 1.5)
        ch7_wide_mot = np.clip(_pool_96_to_48(mot_w96) * 4.5 * dt_scale, 0.0, 1.5)

        aim_vx = float(np.clip(-dx_w * 0.16 * dt_scale, -1.5, 1.5))
        aim_vy = float(np.clip(-dy_w * 0.16 * dt_scale, -1.5, 1.5))
    else:
        ch4_fov_mot = np.zeros((EYE_SIZE, EYE_SIZE), dtype=np.float32)
        ch7_wide_mot = np.zeros((EYE_SIZE, EYE_SIZE), dtype=np.float32)
        aim_vx, aim_vy = 0.0, 0.0

    fov_mot_e = float(ch4_fov_mot[12:36, 12:36].mean())
    wide_mot_e = float(ch7_wide_mot.mean())

    vis = np.stack(
        [ch0_fov_lum, ch1_rg, ch2_by, ch3_fov_tex, ch4_fov_mot, ch5_wide_lum, ch6_wide_tex, ch7_wide_mot],
        axis=0,
    ).astype(np.float32)
    kin = np.array([aim_vx, aim_vy, fov_mot_e, wide_mot_e], dtype=np.float32)
    return vis, kin


class CombatObserverNet(nn.Module):
    """
    Факторизованная мультимасштабная сеть с CoordConv (~142 тыс. параметров):
      • Визуальный ствол НЕ имеет доступа к кулдауну меча -> исключено «читерство» на ритме кликов.
      • Выдаёт:
          entity_logit: есть ли в сцене боевая сущность (моб/игрок)
          reach_logit:  попадает ли сущность под перекрестие на ударной дистанции
          bbox_pred:    (x1, y1, x2, y2) в [0..1] широкого окна
          timing_logit: тактическая готовность удара (кулдаун + клавиши)
          combo_logits: [Strafe_L, Strafe_R, W_Tap, Jump_Crit]
          z_vis:        (B, 64) L2-нормированный эмбеддинг внешнего вида для онлайн-прототипов
    """

    def __init__(self):
        super().__init__()
        # Статическая координатная сетка CoordConv [-1..1] на разрешении 24x24 (даёт точное чувство центра прицела!)
        g = torch.linspace(-1.0, 1.0, 24)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        rr = torch.sqrt(xx ** 2 + yy ** 2)
        self.register_buffer("coord_grid", torch.stack([xx, yy, rr], dim=0).unsqueeze(0))  # (1, 3, 24, 24)

        self.stem = nn.Sequential(
            nn.Conv2d(VIS_CHANNELS, 24, kernel_size=3, stride=2, padding=1),  # -> (24, 24, 24)
            nn.GroupNorm(4, 24),
            nn.SiLU(),
        )
        self.conv_body = nn.Sequential(
            nn.Conv2d(24 + 3, 40, kernel_size=3, stride=2, padding=1),        # -> (40, 12, 12)
            nn.GroupNorm(5, 40),
            nn.SiLU(),
            nn.Conv2d(40, 56, kernel_size=3, stride=2, padding=1),            # -> (56, 6, 6)
            nn.GroupNorm(7, 56),
            nn.SiLU(),
            nn.Conv2d(56, 64, kernel_size=3, stride=2, padding=1),            # -> (64, 3, 3) = 576
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.vis_fc = nn.Sequential(
            nn.Linear(576, 128),
            nn.SiLU(),
        )
        self.embed_proj = nn.Linear(128, EMBED_DIM)

        # Чисто визуальные головы (0% информации о кулдауне меча!)
        self.entity_head = nn.Sequential(
            nn.Linear(128 + KIN_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.reach_head = nn.Sequential(
            nn.Linear(128 + KIN_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.bbox_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

        # Тактическая ветка (тайминг меча и приём комбо после удара)
        self.tac_net = nn.Sequential(
            nn.Linear(TACTICAL_DIM + KIN_DIM, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
        )
        self.timing_head = nn.Sequential(
            nn.Linear(128 + 48, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.combo_head = nn.Sequential(
            nn.Linear(128 + 48, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

        # Лёгкий онлайн-адаптер в пространстве L2-эмбеддингов z_vis (обучается на действиях игрока,
        # меняет ТОЛЬКО entity_logit в разумных пределах и никогда не обходит reach_head или кулдаун!)
        self.online_adapter = nn.Linear(EMBED_DIM, 1, bias=False)
        nn.init.zeros_(self.online_adapter.weight)

    def forward(
        self,
        vis_x: torch.Tensor,
        kin_x: torch.Tensor,
        tac_x: torch.Tensor,
    ) -> dict:
        b = vis_x.shape[0]
        s = self.stem(vis_x)
        coords = self.coord_grid.expand(b, -1, -1, -1)
        feat = self.conv_body(torch.cat([s, coords], dim=1))
        h_vis = self.vis_fc(feat)
        z_vis = F.normalize(self.embed_proj(h_vis), dim=-1)

        vk = torch.cat([h_vis, kin_x], dim=1)
        # Мягкая добавка от онлайн-адаптера ограничена [-2.2, +2.2] логита
        adapter_delta = torch.tanh(self.online_adapter(z_vis).squeeze(1)) * 2.2
        entity_logit = self.entity_head(vk).squeeze(1) + adapter_delta
        reach_logit = self.reach_head(vk).squeeze(1)

        # Предсказание рамки (cx, cy, w, h) -> (x1, y1, x2, y2) в [0..1]
        raw_box = torch.sigmoid(self.bbox_head(h_vis))
        cx, cy, bw, bh = raw_box[:, 0], raw_box[:, 1], raw_box[:, 2] * 0.92 + 0.04, raw_box[:, 3] * 0.92 + 0.05
        x1 = torch.clamp(cx - 0.5 * bw, 0.0, 1.0)
        y1 = torch.clamp(cy - 0.5 * bh, 0.0, 1.0)
        x2 = torch.clamp(cx + 0.5 * bw, 0.0, 1.0)
        y2 = torch.clamp(cy + 0.5 * bh, 0.0, 1.0)
        bbox = torch.stack([x1, y1, x2, y2], dim=1)

        # Тактические головы не искажают визуальный ствол при оценке кулдауна
        ht = self.tac_net(torch.cat([tac_x, kin_x], dim=1))
        vt_joint = torch.cat([h_vis.detach(), ht], dim=1)
        timing_logit = self.timing_head(vt_joint).squeeze(1)
        combo_logits = self.combo_head(torch.cat([h_vis, ht], dim=1))

        p_entity = torch.sigmoid(entity_logit)
        p_reach = torch.sigmoid(reach_logit)
        p_timing = torch.sigmoid(timing_logit)
        p_target = p_entity * p_reach
        p_strike = p_target * p_timing

        return {
            "entity_logit": entity_logit,
            "reach_logit": reach_logit,
            "timing_logit": timing_logit,
            "combo_logits": combo_logits,
            "bbox": bbox,
            "z_vis": z_vis,
            "p_entity": p_entity,
            "p_reach": p_reach,
            "p_timing": p_timing,
            "p_target": p_target,
            "p_strike": p_strike,
        }


# ==============================================================================
# Реалистичный 3D-генератор сцен Minecraft (8 архетипов мобов, 4 биома/освещения,
# честная проективная геометрия и сложные помехи: Луна, цветы, кусты, деревья, стены)
# ==============================================================================

DISTRACTORS = ("none", "moon", "flower", "tree", "pillar")

MOB_ARCHETYPES = (
    "zombie",      # 0: тёмно-зелёная голова + бирюзовый торс + синие ноги + вытянутые руки
    "skeleton",    # 1: тонкий костяной силуэт с просветами между рёбрами и ногами
    "creeper",     # 2: камуфляжная пиксельная зелёная текстура + чёрное лицо крипера + 4 короткие лапы
    "spider",      # 3: широкое тёмно-бурое тело + лапы в стороны + ярко-красные глаза!
    "enderman",    # 4: высокий узкий чёрный силуэт + светящиеся фиолетовые глаза
    "sheep",       # 5: белая/серая/бурая шерсть + бежевая морда + 4 ноги
    "livestock",   # 6: корова/свинья (пятнисто-коричневая или тёпло-розовая — убирает слепоту к тёплым цветам!)
    "player",      # 7: игрок/житель в разной броне (алмазная, железная, золотая, незеритовая, кожаная/красная)
)


def compute_3d_mob_bbox(
    dist_blocks: float,
    offset_x: float,
    offset_y: float,
    mob_kind: str = "zombie",
    size: int = SIM_WIDE_SIZE,
) -> Tuple[Tuple[float, float, float, float], Tuple[int, int, int, int]]:
    """
    Вычисляет точный проективный 3D-хитбокс моба в широком окне:
      возвращает (norm_bbox (x1, y1, x2, y2) в [0..1], pixel_bbox (px1, py1, px2, py2)).
    Соответствует реальной угловой высоте мобов Minecraft в окне 0.62 * H_screen!
    """
    focal = size * FOCAL_RATIO
    if mob_kind == "spider":
        world_h, world_w, eye_drop = 0.92, 1.38, 0.36
    elif mob_kind == "enderman":
        world_h, world_w, eye_drop = 2.75, 0.58, -0.10
    elif mob_kind in ("sheep", "livestock"):
        world_h, world_w, eye_drop = 1.28, 0.92, 0.24
    elif mob_kind == "creeper":
        world_h, world_w, eye_drop = 1.72, 0.60, 0.06
    else:
        world_h, world_w, eye_drop = 1.88, 0.64, 0.0

    z = max(dist_blocks, 1.05)
    h_px = max(6, int(round(focal * world_h / z)))
    w_px = max(5, int(round(focal * world_w / z)))

    cx = int(round(size * 0.5 + offset_x * (size * 0.5)))
    pitch_px = int(round(offset_y * (size * 0.42)))
    # Ноги моба стоят на земле ниже уровня глаз игрока с учётом перспективы
    cy = int(round(size * 0.5 + pitch_px + (focal * eye_drop / z)))

    x1 = cx - w_px // 2
    x2 = cx + w_px - w_px // 2
    y1 = cy - h_px // 2
    y2 = cy + h_px - h_px // 2

    nx1 = float(np.clip(x1 / float(size), 0.0, 1.0))
    ny1 = float(np.clip(y1 / float(size), 0.0, 1.0))
    nx2 = float(np.clip(x2 / float(size), 0.0, 1.0))
    ny2 = float(np.clip(y2 / float(size), 0.0, 1.0))
    return (nx1, ny1, nx2, ny2), (x1, y1, x2, y2)


def render_3d_combat_scene(
    dist_blocks: float,
    offset_x: float,
    offset_y: float,
    mob_kind: str = "zombie",
    hurt_flash: bool = False,
    size: int = SIM_WIDE_SIZE,
    biome: int = 0,
    bg_seed: int = 1,
    distractor: str = "none",
    draw_crosshair: bool = False,
) -> Tuple[np.ndarray, Optional[Tuple[float, float, float, float]]]:
    """
    Рендерит широкую 3D-сцену боя (по умолчанию 192x192, фовеа = центральные 96x96)
    и возвращает (rgb_uint8, exact_norm_bbox_or_None).

    biome:
      0 = дневная равнина/лес, 1 = глубокая ночь (+ Луна/звёзды),
      2 = тёмная каменная пещера, 3 = пустыня/снег/незер.
    distractor (когда моба нет или как фоновая помеха):
      "none", "moon", "flower", "tree", "pillar"
    """
    img = np.empty((size, size, 3), dtype=np.uint8)
    pitch_px = int(round(offset_y * (size * 0.42)))
    pan_px = int(round(offset_x * (size * 0.35)))
    horizon = max(10, min(size - 10, size // 2 + pitch_px))

    variant = bg_seed % 3
    if biome == 0:
        sky_c = (118, 166, 218) if variant != 2 else (145, 180, 215)
        gnd_c = (72, 122, 54) if variant != 1 else (86, 118, 52)
    elif biome == 1:
        sky_c = (12, 16, 34)
        gnd_c = (28, 46, 26)
    elif biome == 2:
        sky_c = (46, 46, 50) if variant == 0 else (32, 30, 34)
        gnd_c = (68, 66, 64) if variant == 0 else (52, 48, 44)
    else:
        if variant == 0:
            sky_c, gnd_c = (135, 178, 224), (194, 178, 128)  # пустыня
        elif variant == 1:
            sky_c, gnd_c = (168, 194, 220), (226, 232, 238)  # снег (белый фон!)
        else:
            sky_c, gnd_c = (54, 16, 16), (96, 36, 34)        # незер (красный фон!)

    img[:horizon, :] = sky_c
    img[horizon:, :] = gnd_c

    # Блочная текстура земли/стен из быстрого LUT
    gh = size - horizon
    oy = (bg_seed * 17 + max(0, pitch_px)) % max(1, 256 - gh)
    ox = (bg_seed * 31 + pan_px) % max(1, 256 - size)
    g_noise = _NOISE_LUT[oy : oy + gh, ox : ox + size] // (2 if biome != 1 else 3)
    img[horizon:, :] = np.clip(img[horizon:, :].astype(np.int16) + g_noise, 0, 255).astype(np.uint8)
    if biome == 2:
        # Текстура каменного потолка/стен пещеры
        oy_c = (bg_seed * 7) % max(1, 256 - horizon)
        c_noise = _NOISE_LUT[oy_c : oy_c + horizon, ox : ox + size] // 2
        img[:horizon, :] = np.clip(img[:horizon, :].astype(np.int16) + c_noise, 0, 255).astype(np.uint8)

    def _fill(x1: int, y1: int, x2: int, y2: int, col: Tuple[int, int, int]) -> None:
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(size, x2), min(size, y2)
        if cx2 > cx1 and cy2 > cy1:
            img[cy1:cy2, cx1:cx2] = col

    # Фоновые деревья или каменные колонны (сдвигаются строго с фоном камеры!)
    if bg_seed > 0 and distractor != "moon":
        tx = ((bg_seed * 43 - pan_px) % (size - 20)) + 10
        if biome == 2:
            _fill(tx, max(0, horizon - 50), tx + 12, min(size, horizon + 18), (58, 56, 54))
        else:
            t_top = max(0, horizon - 38)
            _fill(tx, t_top, tx + 8, min(size, horizon + 10), (94, 70, 42))
            _fill(tx - 10, max(0, t_top - 18), tx + 18, t_top + 2, (46, 98, 40) if biome != 1 else (20, 44, 22))

    # Специальные сложные помехи (Hard Negatives), которые НЕ являются мобами!
    if distractor == "moon":
        # Яркий плоский квадрат Луны или Солнца на небе (в т.ч. прямо на прицеле!)
        msz = 14 + (bg_seed % 8)
        mx = int(round(size * 0.5 + ((bg_seed % 11) - 5) * 4 - pan_px * 0.5))
        my = int(round(min(horizon - msz - 4, size * 0.5 - (bg_seed % 5) * 3)))
        m_col = (240, 238, 216) if biome == 1 else (252, 244, 170)
        _fill(mx - msz // 2, my - msz // 2, mx + msz // 2, my + msz // 2, m_col)
    elif distractor == "flower":
        # Цветы и трава прямо возле прицела (красный мак, жёлтый одуванчик, ромашка, куст)
        f_cols = [(215, 38, 38), (238, 210, 34), (235, 235, 235), (56, 175, 225), (135, 98, 48)]
        fc = f_cols[bg_seed % len(f_cols)]
        fx = int(round(size * 0.5 - pan_px))
        fy = max(horizon + 4, int(round(size * 0.5 + 6)))
        _fill(fx - 2, fy, fx + 2, fy + 14, (44, 132, 42))   # тонкий стебель
        _fill(fx - 6, fy - 7, fx + 6, fy + 2, fc)           # бутон цветка
    elif distractor == "tree":
        # Крупный ствол дерева или куст прямо перед игроком
        tx = int(round(size * 0.5 - pan_px))
        _fill(tx - 12, max(0, horizon - 60), tx + 12, min(size, horizon + 36), (88, 64, 38))
        _fill(tx - 34, max(0, horizon - 82), tx + 34, max(0, horizon - 32), (44, 96, 38))
    elif distractor == "pillar":
        # Стена из блоков прямо по центру
        px = int(round(size * 0.5 - pan_px))
        _fill(px - 24, max(0, horizon - 45), px + 24, min(size, horizon + 40), (112, 110, 108))

    # Если в кадре нет моба — возвращаем чистый фон/помеху и bbox=None
    if dist_blocks > 16.0 or abs(offset_x) > 1.35:
        if draw_crosshair:
            mid = size // 2
            _fill(mid - 4, mid, mid + 5, mid + 1, (230, 230, 230))
            _fill(mid, mid - 4, mid + 1, mid + 5, (230, 230, 230))
        return img, None

    norm_bbox, (bx1, by1, bx2, by2) = compute_3d_mob_bbox(
        dist_blocks, offset_x, offset_y, mob_kind=mob_kind, size=size
    )
    if bx2 <= 1 or by2 <= 1 or bx1 >= size - 1 or by1 >= size - 1:
        return img, None

    bw = max(4, bx2 - bx1)
    bh = max(6, by2 - by1)
    cx = (bx1 + bx2) // 2

    # Освещённость сцены влияет на яркость моба (ночь/пещера темнее дня — учит инвариантности!)
    shade = 0.58 if biome == 1 else (0.72 if biome == 2 else 1.0)

    def _sc(rgb_t: Tuple[int, int, int]) -> Tuple[int, int, int]:
        if hurt_flash:
            # Красная вспышка урона в Minecraft смешивает текстуру моба с ярко-красным!
            return (
                min(255, int(rgb_t[0] * 0.35 + 160)),
                int(rgb_t[1] * 0.32 + 18),
                int(rgb_t[2] * 0.32 + 18),
            )
        return (
            int(np.clip(rgb_t[0] * shade, 0, 255)),
            int(np.clip(rgb_t[1] * shade, 0, 255)),
            int(np.clip(rgb_t[2] * shade, 0, 255)),
        )

    # Рисуем анатомическую структуру конкретного типа моба
    if mob_kind == "skeleton":
        bone = _sc((214, 214, 208))
        dark_bone = _sc((155, 155, 150))
        eye_c = (24, 24, 24)
        hh = max(3, int(bh * 0.24))
        hw = max(3, int(bw * 0.72))
        _fill(cx - hw // 2, by1, cx + hw // 2, by1 + hh, bone)
        _fill(cx - hw // 3, by1 + hh // 2, cx - 1, by1 + hh // 2 + max(1, hh // 5), eye_c)
        _fill(cx + 1, by1 + hh // 2, cx + hw // 3, by1 + hh // 2 + max(1, hh // 5), eye_c)
        # Позвоночник, рёбра и тонкие кости рук/ног с просветами фона!
        spine_w = max(2, bw // 5)
        torso_bot = by1 + int(bh * 0.60)
        _fill(cx - spine_w // 2, by1 + hh, cx + spine_w // 2, torso_bot, dark_bone)
        for ry in range(by1 + hh + 2, torso_bot, max(3, bh // 11)):
            _fill(cx - bw // 3, ry, cx + bw // 3, ry + max(1, bh // 22), bone)
        arm_w = max(1, bw // 6)
        _fill(bx1, by1 + hh, bx1 + arm_w, torso_bot + 2, dark_bone)
        _fill(bx2 - arm_w, by1 + hh, bx2, torso_bot + 2, dark_bone)
        _fill(cx - bw // 4, torso_bot, cx - bw // 4 + arm_w, by2, bone)
        _fill(cx + bw // 4 - arm_w, torso_bot, cx + bw // 4, by2, bone)

    elif mob_kind == "creeper":
        base_g = _sc((74, 156, 62))
        dark_g = _sc((46, 108, 38))
        hh = max(3, int(bh * 0.27))
        hw = max(3, int(bw * 0.76))
        torso_bot = by1 + int(bh * 0.76)
        tw = max(3, int(bw * 0.66))
        _fill(cx - hw // 2, by1, cx + hw // 2, by1 + hh, base_g)
        _fill(cx - tw // 2, by1 + hh, cx + tw // 2, torso_bot, base_g)
        _fill(bx1, torso_bot, cx - 1, by2, dark_g)
        _fill(cx + 1, torso_bot, bx2, by2, dark_g)
        # Шахматная пиксельная текстура крипера + культовое чёрное лицо
        cy1, cy2 = max(0, by1), min(size, torso_bot)
        cx1, cx2 = max(0, cx - hw // 2), min(size, cx + hw // 2)
        if cy2 > cy1 and cx2 > cx1 and not hurt_flash:
            chk = _CHECKER_LUT[: cy2 - cy1, : cx2 - cx1, None] * 26 - 13
            img[cy1:cy2, cx1:cx2] = np.clip(img[cy1:cy2, cx1:cx2].astype(np.int16) + chk, 0, 255).astype(np.uint8)
        ew = max(1, hw // 5)
        ey = by1 + hh // 3
        _fill(cx - ew - 1, ey, cx - 1, ey + ew, (18, 22, 18))
        _fill(cx + 1, ey, cx + ew + 1, ey + ew, (18, 22, 18))
        _fill(cx - ew // 2 - 1, ey + ew, cx + ew // 2 + 1, by1 + int(hh * 0.85), (18, 22, 18))

    elif mob_kind == "spider":
        body_c = _sc((46, 38, 34))
        leg_c = _sc((34, 28, 25))
        mid_y = (by1 + by2) // 2
        bh_core = max(3, int(bh * 0.52))
        bw_core = max(4, int(bw * 0.54))
        _fill(cx - bw_core // 2, mid_y - bh_core // 2, cx + bw_core // 2, mid_y + bh_core // 2, body_c)
        # Боковые лапы паука и светящиеся красные глаза
        for k in (-1, 0, 1):
            ly = mid_y + k * max(2, bh_core // 3)
            _fill(bx1, ly, cx - bw_core // 2, ly + max(2, bh // 7), leg_c)
            _fill(cx + bw_core // 2, ly, bx2, ly + max(2, bh // 7), leg_c)
        ew = max(1, bw_core // 5)
        _fill(cx - ew - 1, mid_y - 1, cx - 1, mid_y + max(1, ew), (225, 28, 28))
        _fill(cx + 1, mid_y - 1, cx + ew + 1, mid_y + max(1, ew), (225, 28, 28))

    elif mob_kind == "enderman":
        eb = _sc((20, 18, 24))
        hh = max(3, int(bh * 0.18))
        hw = max(3, int(bw * 0.70))
        torso_bot = by1 + int(bh * 0.48)
        _fill(cx - hw // 2, by1, cx + hw // 2, by1 + hh, eb)
        _fill(cx - bw // 3, by1 + hh, cx + bw // 3, torso_bot, eb)
        lw = max(1, bw // 6)
        _fill(cx - bw // 4, torso_bot, cx - bw // 4 + lw, by2, eb)
        _fill(cx + bw // 4 - lw, torso_bot, cx + bw // 4, by2, eb)
        _fill(bx1, by1 + hh, bx1 + lw, by1 + int(bh * 0.78), eb)
        _fill(bx2 - lw, by1 + hh, bx2, by1 + int(bh * 0.78), eb)
        # Светящиеся фиолетовые глаза
        ey = by1 + hh // 2
        _fill(cx - hw // 3, ey, cx - 1, ey + max(1, hh // 5), (220, 95, 250))
        _fill(cx + 1, ey, cx + hw // 3, ey + max(1, hh // 5), (220, 95, 250))

    elif mob_kind in ("sheep", "livestock"):
        if mob_kind == "sheep":
            wool_pal = [(232, 232, 228), (165, 165, 162), (98, 72, 52)]
            body_c = _sc(wool_pal[bg_seed % 3])
            face_c = _sc((196, 172, 142))
        else:
            # Корова или свинья (коричневый / тёпло-розовый — учит сеть видеть любые цвета!)
            if bg_seed % 2 == 0:
                body_c, face_c = _sc((96, 66, 44)), _sc((185, 180, 172))
            else:
                body_c, face_c = _sc((226, 146, 142)), _sc((234, 158, 154))
        body_top = by1 + int(bh * 0.16)
        body_bot = by1 + int(bh * 0.72)
        _fill(bx1 + bw // 10, body_top, bx2 - bw // 10, body_bot, body_c)
        hh = max(3, int(bh * 0.34))
        hw = max(3, int(bw * 0.42))
        _fill(cx - hw // 2, by1, cx + hw // 2, by1 + hh, face_c)
        lw = max(2, bw // 6)
        _fill(bx1 + bw // 8, body_bot, bx1 + bw // 8 + lw, by2, face_c)
        _fill(bx2 - bw // 8 - lw, body_bot, bx2 - bw // 8, by2, face_c)
        _fill(cx - hw // 3, by1 + hh // 3, cx - hw // 3 + max(1, hw // 5), by1 + hh // 3 + 2, (25, 25, 25))
        _fill(cx + hw // 6, by1 + hh // 3, cx + hw // 6 + max(1, hw // 5), by1 + hh // 3 + 2, (25, 25, 25))

    else:
        # Zombie или Player/Villager в броне разных цветов
        if mob_kind == "zombie":
            c_head = _sc((82, 138, 72))
            c_body = _sc((48, 122, 154))
            c_legs = _sc((54, 58, 118))
        else:
            palettes = [
                ((205, 162, 134), (72, 208, 218), (62, 185, 198)),   # алмазная броня
                ((196, 154, 124), (198, 200, 204), (172, 174, 178)), # железная броня
                ((188, 145, 116), (58, 52, 56), (48, 44, 48)),       # незеритовая (тёмная!)
                ((210, 168, 138), (186, 52, 48), (94, 68, 46)),      # красная куртка / кожаная броня!
                ((175, 132, 106), (226, 192, 58), (138, 104, 54)),   # золотая броня
            ]
            ph, pb, pl = palettes[bg_seed % len(palettes)]
            c_head, c_body, c_legs = _sc(ph), _sc(pb), _sc(pl)

        hh = max(3, int(bh * 0.25))
        hw = max(3, int(bw * 0.56))
        torso_bot = by1 + int(bh * 0.63)
        _fill(cx - hw // 2, by1, cx + hw // 2, by1 + hh, c_head)
        _fill(bx1, by1 + hh, bx2, torso_bot, c_body)
        leg_w = max(2, int(bw * 0.26))
        _fill(cx - leg_w - 1, torso_bot, cx - 1, by2, c_legs)
        _fill(cx + 1, torso_bot, cx + leg_w + 1, by2, c_legs)
        # Глаза на лице (важный структурный признак живой цели)
        ey = by1 + hh // 2
        _fill(cx - hw // 3, ey, cx - 1, ey + max(1, hh // 6), (28, 28, 34))
        _fill(cx + 1, ey, cx + hw // 3, ey + max(1, hh // 6), (28, 28, 34))

    # Лёгкая внутренняя текстура на поверхности моба
    my1, my2 = max(0, by1), min(size, by2)
    mx1, mx2 = max(0, bx1), min(size, bx2)
    if my2 > my1 and mx2 > mx1 and not hurt_flash:
        m_noise = _NOISE_LUT[: my2 - my1, : mx2 - mx1] // 2
        img[my1:my2, mx1:mx2] = np.clip(img[my1:my2, mx1:mx2].astype(np.int16) + m_noise, 0, 255).astype(np.uint8)

    if draw_crosshair:
        mid = size // 2
        _fill(mid - 4, mid, mid + 5, mid + 1, (232, 232, 232))
        _fill(mid, mid - 4, mid + 1, mid + 5, (232, 232, 232))

    return img, norm_bbox


def generate_combat_pretrain_data(n_samples: int = 32_000, seed: int = 2026):
    """
    Генерирует мультимасштабный датасет для честного обучения без костылей:
      • 26% кадров — сложные негативы без мобов (Луна/Солнце, цветы, кусты, деревья, стены, пустые биомы)
      • 74% кадров — все 8 архетипов мобов на дистанциях 1.35..7.5 блоков во всех 4 биомах
      • hurt_flash НЕ обнуляет y_entity и y_bbox (сеть не слепнет от красного цвета!), а влияет только на y_timing.
    """
    rng = np.random.default_rng(seed)
    vis_arr = np.zeros((n_samples, VIS_CHANNELS, EYE_SIZE, EYE_SIZE), dtype=np.float32)
    kin_arr = np.zeros((n_samples, KIN_DIM), dtype=np.float32)
    tac_arr = np.zeros((n_samples, TACTICAL_DIM), dtype=np.float32)

    y_entity = np.zeros(n_samples, dtype=np.float32)
    y_reach = np.zeros(n_samples, dtype=np.float32)
    y_timing = np.zeros(n_samples, dtype=np.float32)
    y_strike = np.zeros(n_samples, dtype=np.float32)
    y_bbox = np.zeros((n_samples, 4), dtype=np.float32)
    y_combo = np.zeros(n_samples, dtype=np.int64)
    # Тип объекта: 0..7 — архетип моба (MOB_ARCHETYPES), 8+k — помеха DISTRACTORS[k] (для отчёта по классам)
    y_kind = np.zeros(n_samples, dtype=np.int64)

    distractors = DISTRACTORS

    for i in range(n_samples):
        has_mob = bool(rng.random() > 0.26)
        biome = int(rng.integers(0, 4))
        bg_s = int(rng.integers(1, 500))
        dt_f = float(rng.uniform(0.026, 0.056))
        xhair = bool(rng.random() < 0.55)

        cd_sec = float(rng.uniform(0.04, 1.35))
        cd_ready = float(cd_sec >= SWORD_COOLDOWN_SEC * COOLDOWN_READY_RATIO)
        cd_ratio = min(cd_sec / SWORD_COOLDOWN_SEC, 1.5)
        w_key = 1.0 if rng.random() < 0.65 else 0.0
        strafe_dir = float(rng.choice([-1.0, 0.0, 1.0]))
        jump_key = 1.0 if rng.random() < 0.22 else 0.0
        recent_swing = float(cd_sec < 0.24)

        if not has_mob:
            d_idx = int(rng.integers(0, len(distractors)))
            dist_type = distractors[d_idx]
            y_kind[i] = len(MOB_ARCHETYPES) + d_idx
            if dist_type == "moon" and biome == 2:
                biome = 1  # Луна на ночном небе
            off_x = float(rng.normal(0.0, 0.25))
            off_y = float(rng.normal(0.0, 0.18))
            pan_vx = float(rng.normal(0.0, 0.55))
            pan_vy = float(rng.normal(0.0, 0.30))

            f_prev, _ = render_3d_combat_scene(
                40.0, off_x - pan_vx * 0.06, off_y - pan_vy * 0.06,
                biome=biome, bg_seed=bg_s, distractor=dist_type, draw_crosshair=xhair,
            )
            f_curr, _ = render_3d_combat_scene(
                40.0, off_x, off_y,
                biome=biome, bg_seed=bg_s, distractor=dist_type, draw_crosshair=xhair,
            )
            vis, kin = extract_vision_features(f_curr, f_prev, dt=dt_f)
            vis_arr[i] = vis
            kin_arr[i] = kin
            tac_arr[i] = [cd_ready, cd_ratio, w_key, strafe_dir, jump_key, recent_swing]
            y_timing[i] = float(cd_ready > 0.5 and recent_swing < 0.5)
            continue

        k_idx = int(rng.integers(0, len(MOB_ARCHETYPES)))
        mob_kind = MOB_ARCHETYPES[k_idx]
        y_kind[i] = k_idx
        dist = float(rng.uniform(1.38, 7.40))
        approach_v = float(rng.uniform(-1.8, 2.6))
        mob_strafe_v = float(rng.normal(0.0, 0.45))
        off_x = float(rng.normal(0.0, 0.36))
        off_y = float(rng.normal(0.0, 0.20))
        cam_vx = float(rng.normal(-off_x * 0.4, 0.22))
        cam_vy = float(rng.normal(-off_y * 0.4, 0.14))

        # Красная вспышка бывает у только что ударенного моба, но и иногда независимо (огонь/зелье),
        # чтобы сеть знала: красный моб — ВСЁ ЕЩЁ МОБ (y_entity=1)!
        in_hurt = bool((cd_sec < 0.24 and dist < 3.8) or (rng.random() < 0.06))
        bg_dist = "flower" if rng.random() < 0.15 else ("moon" if (biome == 1 and rng.random() < 0.15) else "none")

        prev_dist = max(1.15, dist + approach_v * dt_f)
        prev_off_x = off_x - (cam_vx + mob_strafe_v) * dt_f * 0.85
        prev_off_y = off_y - cam_vy * dt_f * 0.85

        f_prev, _ = render_3d_combat_scene(
            prev_dist, prev_off_x, prev_off_y,
            mob_kind=mob_kind, hurt_flash=in_hurt, biome=biome, bg_seed=bg_s,
            distractor=bg_dist, draw_crosshair=xhair,
        )
        f_curr, bbox = render_3d_combat_scene(
            dist, off_x, off_y,
            mob_kind=mob_kind, hurt_flash=in_hurt, biome=biome, bg_seed=bg_s,
            distractor=bg_dist, draw_crosshair=xhair,
        )
        vis, kin = extract_vision_features(f_curr, f_prev, dt=dt_f)
        vis_arr[i] = vis
        kin_arr[i] = kin
        tac_arr[i] = [cd_ready, cd_ratio, w_key, strafe_dir, jump_key, recent_swing]

        if bbox is None:
            continue

        bx1, by1, bx2, by2 = bbox
        # Проверяем, находится ли перекрестие (0.5, 0.5) широкого окна внутри хитбокса моба (с небольшим допуском упреждения)
        pad_x = 0.015
        pad_y = 0.015
        on_crosshair = (bx1 - pad_x <= 0.5 <= bx2 + pad_x) and (by1 - pad_y <= 0.5 <= by2 + pad_y)

        dist_soon = dist - max(0.0, approach_v) * STRIKE_LEAD_WINDOW_SEC
        in_distance = (dist <= REACH_BLOCKS) or (dist_soon <= REACH_BLOCKS - 0.08)

        reach_ok = bool(on_crosshair and in_distance)
        timing_ok = bool((cd_ready > 0.5) and (not (cd_sec < 0.24)))

        y_entity[i] = 1.0
        y_bbox[i] = [bx1, by1, bx2, by2]
        y_reach[i] = 1.0 if reach_ok else 0.0
        y_timing[i] = 1.0 if timing_ok else 0.0
        y_strike[i] = 1.0 if (reach_ok and timing_ok) else 0.0

        if jump_key > 0.5:
            y_combo[i] = 3
        elif dist < 2.15:
            y_combo[i] = 2
        elif off_x >= 0.0:
            y_combo[i] = 0
        else:
            y_combo[i] = 1

    return {
        "vis": torch.from_numpy(vis_arr),
        "kin": torch.from_numpy(kin_arr),
        "tac": torch.from_numpy(tac_arr),
        "y_entity": torch.from_numpy(y_entity),
        "y_reach": torch.from_numpy(y_reach),
        "y_timing": torch.from_numpy(y_timing),
        "y_strike": torch.from_numpy(y_strike),
        "y_bbox": torch.from_numpy(y_bbox),
        "y_combo": torch.from_numpy(y_combo),
        "y_kind": torch.from_numpy(y_kind),
    }
