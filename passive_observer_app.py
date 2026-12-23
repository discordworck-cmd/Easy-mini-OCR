# -*- coding: utf-8 -*-
"""
Пассивный боевой наблюдатель (Shadow Mode) — без эвристик по цвету и без «костылей».

Всё различение «моб / не моб» и хитбокс цели делает нейросеть (см. combat_brain.py):
  • мультимасштабное зрение: широкое поле (~0.62 высоты экрана) + центральная фовеа;
  • факторизованные головы: entity (есть сущность) · reach (под прицелом и в радиусе удара) ·
    timing (готовность меча) · bbox (нейро-хитбокс) · combo (приём после удара);
  • красная вспышка урона НЕ отключает цель — сеть обучена видеть моба и в этот момент.

Онлайн-адаптация на твоих действиях (честная и ограниченная):
  • ты бьёшь цель, а ИИ молчал  -> кадры ДО удара становятся положительными примерами «это цель»;
  • ИИ дал «УДАР!», ты ударил позже на >= 50 мс -> +3 балла и тоже положительный пример;
  • ИИ дал «УДАР!», ты не бил -> лёгкий штраф −1 и слабый отрицательный пример;
  • обучается только лёгкий адаптер внешнего вида + голова комбо, а размеченные якоря
    из симулятора удерживают калибровку (нет «забывания» и нет дрейфа в цветы/Луну).

Очки: засчитываются ТОЛЬКО если сигнал «УДАР!» горел до клика минимум MIN_LEAD_SEC.
Срабатывание «в тот же кадр» очков не даёт — нельзя набирать счёт, просыпаясь в момент клика.
"""

from __future__ import annotations

import copy
import ctypes
import ctypes.wintypes
import io
import math
import os
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageGrab

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))

from combat_brain import (  # noqa: E402
    COOLDOWN_READY_RATIO,
    DISTRACTORS,
    ENTITY_VIS_THRESHOLD,
    MOB_ARCHETYPES,
    PRED_MATCH_WINDOW_SEC,
    REACH_BLOCKS,
    REF_DT,
    SIM_WIDE_SIZE,
    STRIKE_THRESHOLD,
    SWORD_COOLDOWN_SEC,
    CombatObserverNet,
    extract_vision_features,
    generate_combat_pretrain_data,
    get_screen_capture_sizes,
    render_3d_combat_scene,
)

PRETRAINED_PATH = DIR / "pvp_combat_brain.pt"
PERSONAL_PATH = DIR / "pvp_combat_personal_v2.pt"
DATASET_PATH = DIR / "real_combat_dataset.npz"

from train_from_real_npz import train_on_real_npz  # noqa: E402

COMBO_NAMES = [
    "Стрейф ВЛЕВО (A)",
    "Стрейф ВПРАВО (D)",
    "Сброс спринта (W-tap)",
    "Прыжок-КРИТ (Space)",
]

HIT_REWARD_POINTS = 3     # щедрая награда за удар, предсказанный заранее
FALSE_START_PENALTY = 1   # мягкий штраф за сигнал без удара
MIN_LEAD_SEC = 0.05       # сигнал должен гореть минимум 50 мс до клика, иначе очков нет

IS_WINDOWS = sys.platform == "win32"

# Коды клавиш Windows для СТРОГО ПАССИВНОГО чтения (GetAsyncKeyState — только чтение!)
VK_LBUTTON = 0x01
VK_SPACE = 0x20
VK_W = 0x57
VK_A = 0x41
VK_D = 0x44
VK_F8 = 0x77   # Включить / Пауза записи NPZ (пропуск ненужных моментов)
VK_F9 = 0x78   # Отменить последнюю метку удара
VK_OEM_3 = 0xC0     # Клавиша Ё / ` — метка УДАРА (не конфликтует с YouTube и браузером!)
VK_XBUTTON1 = 0x05  # Боковая кнопка мыши — тоже метка УДАРА
CURSOR_SHOWING = 0x00000001
GA_ROOT = 2
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
OVERLAY_KEY_COLOR = "#010203"

if IS_WINDOWS:
    class _CURSORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.wintypes.DWORD),
            ("flags", ctypes.wintypes.DWORD),
            ("hCursor", ctypes.wintypes.HANDLE),
            ("ptScreenPos", ctypes.wintypes.POINT),
        ]


# ----------------------------------------------------------------------------
# Системные помощники (Windows)
# ----------------------------------------------------------------------------

def enable_dpi_awareness() -> None:
    """Физические пиксели на Windows (устраняет смещение захвата при масштабе 125%/150%)."""
    if not IS_WINDOWS:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def is_key_down(vk_code: int) -> bool:
    if not IS_WINDOWS:
        return False
    try:
        return (ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000) != 0
    except OSError:
        return False


def poll_key_edge(vk_code: int, prev_down: bool) -> Tuple[bool, bool]:
    """
    Ловит даже сверхбыстрые клики (< 20 мс) между кадрами через младший бит 0x0001 GetAsyncKeyState.
    Возвращает (нажато_ли_сейчас_или_между_кадрами, зажато_ли_прямо_сейчас).
    """
    if not IS_WINDOWS:
        return False, False
    try:
        state = ctypes.windll.user32.GetAsyncKeyState(vk_code)
        down_now = (state & 0x8000) != 0
        pressed_since_last = (state & 0x0001) != 0
        edge = (not prev_down) and (down_now or pressed_since_last)
        return edge, down_now
    except OSError:
        return False, False


def is_os_cursor_visible() -> bool:
    """В бою Minecraft курсор скрыт; в инвентаре/меню/чате он виден."""
    if not IS_WINDOWS:
        return False
    try:
        ci = _CURSORINFO()
        ci.cbSize = ctypes.sizeof(_CURSORINFO)
        if ctypes.windll.user32.GetCursorInfo(ctypes.byref(ci)):
            return bool(ci.flags & CURSOR_SHOWING)
    except OSError:
        pass
    return False


def _root_hwnd(win: tk.Misc) -> int:
    win.update_idletasks()
    wid = win.winfo_id()
    return int(ctypes.windll.user32.GetAncestor(wid, GA_ROOT) or wid)


def is_own_window_foreground(root: tk.Tk) -> bool:
    if not IS_WINDOWS:
        return False
    try:
        fg = ctypes.windll.user32.GetForegroundWindow()
        if not fg:
            return False
        return int(fg) in (root.winfo_id(), _root_hwnd(root))
    except Exception:
        return False


def exclude_window_from_capture(win: tk.Misc) -> bool:
    """Скрывает окно от ImageGrab/записи экрана (Windows 10 2004+): наблюдатель не видит сам себя."""
    if not IS_WINDOWS:
        return False
    try:
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(_root_hwnd(win), WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def make_window_clickthrough_overlay(win: tk.Toplevel) -> bool:
    """Окно-оверлей: не перехватывает клики и фокус, исключено из захвата экрана."""
    if not IS_WINDOWS:
        return False
    try:
        hwnd = _root_hwnd(win)
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(
            hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        )
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def load_checkpoint_state(path: Path) -> Optional[Dict[str, torch.Tensor]]:
    if not path.exists():
        return None
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"]
    return None


def try_load_state(model: CombatObserverNet, state: Optional[Dict[str, torch.Tensor]]) -> bool:
    if state is None:
        return False
    try:
        model.load_state_dict(state, strict=True)
        return True
    except Exception:
        return False


def pil_to_tk(pil_rgb: Image.Image) -> tk.PhotoImage:
    buf = io.BytesIO()
    pil_rgb.save(buf, format="PPM")
    return tk.PhotoImage(data=buf.getvalue())


def detect_panoramic_flank_target(
    full_curr: np.ndarray,
    full_prev: Optional[np.ndarray],
    inner_box_norm: Tuple[float, float, float, float],
    dt: float = REF_DT,
) -> Optional[Tuple[str, float, float, float]]:
    """
    Панорамный периферийный радар по ВСЕМУ экрану за пределами центрального квадрата захвата!
    Сжимает экран до 96×54, компенсирует поворот камеры (1D-сдвиг фона) и находит движущиеся цели
    на флангах (слева/справа/сверху), чтобы ИИ заранее предупреждал о подходе врага до входа в квадрат.
    Возвращает (side: 'left'|'right'|'top'|'bottom', norm_x, norm_y, strength) или None.
    """
    if full_prev is None or full_prev.shape != full_curr.shape or full_curr.ndim != 3:
        return None
    h, w = full_curr.shape[:2]
    if h < 120 or w < 160:
        return None

    gh, gw = 54, 96
    ys = np.linspace(0, h - 1, gh, dtype=np.int32)
    xs = np.linspace(0, w - 1, gw, dtype=np.int32)
    c_sm = full_curr[np.ix_(ys, xs)].astype(np.float32) * (1.0 / 255.0)
    p_sm = full_prev[np.ix_(ys, xs)].astype(np.float32) * (1.0 / 255.0)

    gc = 0.299 * c_sm[:, :, 0] + 0.587 * c_sm[:, :, 1] + 0.114 * c_sm[:, :, 2]
    gp = 0.299 * p_sm[:, :, 0] + 0.587 * p_sm[:, :, 1] + 0.114 * p_sm[:, :, 2]

    # Быстрая оценка глобального сдвига камеры по горизонтали и вертикали
    pxc = gc[6:14, :].mean(axis=0)
    pxp = gp[6:14, :].mean(axis=0)
    pxc -= pxc.mean()
    pxp -= pxp.mean()
    best_dx, best_v = 0, -1e9
    if float(np.dot(pxc, pxc) * np.dot(pxp, pxp)) > 1e-6:
        for s in range(-5, 6):
            v = float(np.dot(pxc[:s], pxp[-s:])) / (gw + s) if s < 0 else (
                float(np.dot(pxc[s:], pxp[:-s])) / (gw - s) if s > 0 else float(np.dot(pxc, pxp)) / gw
            )
            if v > best_v:
                best_v, best_dx = v, s

    # Сдвигаем p_sm по горизонтали для компенсации панорамирования камеры
    aligned = p_sm.copy()
    if best_dx > 0:
        aligned[:, best_dx:] = p_sm[:, : gw - best_dx]
        aligned[:, :best_dx] = p_sm[:, 0:1]
    elif best_dx < 0:
        aligned[:, : gw + best_dx] = p_sm[:, -best_dx:]
        aligned[:, gw + best_dx :] = p_sm[:, -1:]

    safe_dt = float(np.clip(dt, 0.012, 0.200))
    dt_scale = float(np.clip(REF_DT / safe_dt, 0.4, 2.5))
    diff = np.abs(c_sm - aligned).mean(axis=2)
    bg_med = float(np.median(diff[::2, ::2]))
    mot = np.clip((diff - bg_med * 1.15) * 4.5 * dt_scale, 0.0, 1.0)

    # Исключаем центральный квадрат (его уже видит сама нейросеть), хотбар/руку снизу и края экрана
    ix1 = int(round(inner_box_norm[0] * gw))
    iy1 = int(round(inner_box_norm[1] * gh))
    ix2 = int(round(inner_box_norm[2] * gw))
    iy2 = int(round(inner_box_norm[3] * gh))
    mask = np.ones((gh, gw), dtype=bool)
    mask[max(0, iy1) : min(gh, iy2), max(0, ix1) : min(gw, ix2)] = False
    mask[:3, :] = False
    mask[-10:, :] = False   # хотбар, чат и рука с мечом внизу экрана
    mask[:, :2] = False
    mask[:, -2:] = False

    hot = (mot >= 0.24) & mask
    hy, hx = np.nonzero(hot)
    if hx.size < 10:
        return None
    weights = mot[hy, hx]
    strength = float(weights.mean())
    if strength < 0.28:
        return None

    cx_norm = float(np.average(hx, weights=weights)) / float(gw)
    cy_norm = float(np.average(hy, weights=weights)) / float(gh)
    dx_c = cx_norm - 0.5
    dy_c = cy_norm - 0.5
    if abs(dx_c) >= abs(dy_c):
        side = "left" if dx_c < 0 else "right"
    else:
        side = "top" if dy_c < 0 else "bottom"
    return side, cx_norm, cy_norm, min(1.0, strength)


# ----------------------------------------------------------------------------
# Запись реальных срезов в NPZ по горячим клавишам (F8 = REC/ПАУЗА, F7 = УДАР, F9 = ОТМЕНА)
# ----------------------------------------------------------------------------

class RealDatasetRecorder:
    """
    Собирает реальный датасет кадров (vis, kin, tac, y_strike) в real_combat_dataset.npz
    во время просмотра видео или игры в Minecraft:
      • F8 — включить / поставить на паузу запись (чтобы не писать интро, меню и паузы);
      • F7 — отметить удар: берёт срез ДО момента нажатия (с поправкой на реакцию 60..340 мс) как y=1;
      • F9 — отменить последнюю метку удара;
      • спокойные кадры (y=0) коммитятся с задержкой 0.55 с, чтобы кадр прямо перед нажатием F7
        никогда не попал в негативы!
    """

    def __init__(self, path: Path = DATASET_PATH):
        self.path = path
        self.recording = False
        self.ever_used = False
        self.vis_list: List[np.ndarray] = []
        self.kin_list: List[np.ndarray] = []
        self.tac_list: List[np.ndarray] = []
        self.y_list: List[float] = []
        self._pending_negs: Deque[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=40)
        self._last_neg_enqueue_t = 0.0
        self._last_mark_t = -10.0
        self._mark_sizes: List[int] = []
        self._marks_since_save = 0
        self._negs_since_save = 0
        self._save_lock = threading.Lock()
        self._save_in_progress = False
        self._save_pending = False
        self._last_save_t = 0.0
        self.load()

    @property
    def n_total(self) -> int:
        return len(self.y_list)

    @property
    def n_pos(self) -> int:
        return sum(1 for y in self.y_list if y > 0.5)

    @property
    def n_neg(self) -> int:
        return len(self.y_list) - self.n_pos

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            d = np.load(self.path)
            vis, kin, tac, y = d["vis"], d["kin"], d["tac"], d["y_strike"]
            self.vis_list = [vis[i].astype(np.float16) for i in range(len(y))]
            self.kin_list = [kin[i].astype(np.float32) for i in range(len(y))]
            self.tac_list = [tac[i].astype(np.float32) for i in range(len(y))]
            self.y_list = [float(y[i]) for i in range(len(y))]
        except Exception:
            pass

    def _write_snapshot(self) -> None:
        if not self.y_list:
            return
        n = min(len(self.vis_list), len(self.kin_list), len(self.tac_list), len(self.y_list))
        if n == 0:
            return
        vis_arr = np.stack(self.vis_list[:n], axis=0).astype(np.float16)
        kin_arr = np.stack(self.kin_list[:n], axis=0).astype(np.float32)
        tac_arr = np.stack(self.tac_list[:n], axis=0).astype(np.float32)
        y_arr = np.array(self.y_list[:n], dtype=np.float32)
        tmp = self.path.with_suffix(".tmp.npz")
        try:
            np.savez_compressed(tmp, vis=vis_arr, kin=kin_arr, tac=tac_arr, y_strike=y_arr)
            os.replace(tmp, self.path)
        except Exception as exc:
            print(f"[NPZ] Ошибка сохранения {self.path}: {exc}", flush=True)
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def save(self, async_mode: bool = False) -> None:
        if not self.y_list:
            return
        if not async_mode:
            with self._save_lock:
                self._write_snapshot()
            self._last_save_t = time.perf_counter()
            return

        # Не плодим десятки потоков с копиями по 190 МБ: максимум один фоновый поток записи!
        if self._save_in_progress:
            self._save_pending = True
            return
        self._save_in_progress = True
        self._last_save_t = time.perf_counter()

        def _worker() -> None:
            try:
                while True:
                    self._save_pending = False
                    with self._save_lock:
                        self._write_snapshot()
                    if not self._save_pending:
                        break
            finally:
                self._save_in_progress = False

        threading.Thread(target=_worker, daemon=True).start()

    def toggle(self, now: float) -> bool:
        self.ever_used = True
        self.recording = not self.recording
        if not self.recording:
            self._pending_negs.clear()
            self.save(async_mode=True)
        else:
            self._last_neg_enqueue_t = now
        return self.recording

    def push_frame(self, now: float, vis: np.ndarray, kin: np.ndarray, tac: np.ndarray) -> None:
        if not self.recording:
            return
        # 1) Коммитим отложенные спокойные кадры старше 0.55 с (только если рядом не было метки удара)
        while self._pending_negs and (now - self._pending_negs[0][0]) >= 0.55:
            tf, fv, fk, ft = self._pending_negs.popleft()
            if abs(tf - self._last_mark_t) >= 0.50:
                self.vis_list.append(fv.astype(np.float16))
                self.kin_list.append(fk)
                self.tac_list.append(ft)
                self.y_list.append(0.0)
                self._negs_since_save += 1
                if self._negs_since_save >= 20 and (now - self._last_save_t) >= 4.0:
                    self._negs_since_save = 0
                    self.save(async_mode=True)

        # 2) Ставим в очередь новый кандидат на спокойный фон каждые 0.40 с
        if (now - self._last_neg_enqueue_t) >= 0.40 and (now - self._last_mark_t) >= 0.45:
            self._pending_negs.append((now, vis.copy(), kin.copy(), tac.copy()))
            self._last_neg_enqueue_t = now

    def mark_strike(
        self,
        now: float,
        recent_frames: Deque[Tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    ) -> int:
        """
        Записывает срез кадров ДО/в момент нажатия F7 (60..340 мс назад, до 3 кадров) как y=1.0
        и очищает отложенные негативы вблизи метки, чтобы не было противоречивых данных.
        """
        self.ever_used = True
        self._last_mark_t = now
        # Выкидываем из очереди негативов всё, что было снято за последние 0.60 с
        self._pending_negs = deque(
            (item for item in self._pending_negs if (now - item[0]) > 0.60),
            maxlen=40,
        )

        # Берём до 3 кадров из окна реакции человека (60..340 мс до нажатия F7)
        candidates = [
            (tf, fv, fk, ft) for (tf, fv, fk, ft) in recent_frames
            if 0.06 <= (now - tf) <= 0.34
        ]
        if not candidates and recent_frames:
            candidates = [recent_frames[-1]]
        if len(candidates) > 3:
            idxs = np.linspace(0, len(candidates) - 1, 3, dtype=np.int32)
            candidates = [candidates[int(i)] for i in idxs]

        added = 0
        for _, fv, fk, ft in candidates:
            # На видео клик мыши не нажимался -> фиксируем tac с готовым мечом
            ft_clean = ft.copy()
            ft_clean[0] = 1.0
            ft_clean[1] = 1.0
            ft_clean[5] = 0.0
            self.vis_list.append(fv.astype(np.float16))
            self.kin_list.append(fk.copy())
            self.tac_list.append(ft_clean)
            self.y_list.append(1.0)
            added += 1

        if added > 0:
            self._mark_sizes.append(added)
            self._marks_since_save += 1
            if (now - self._last_save_t) >= 4.0 or self._marks_since_save >= 10:
                self._marks_since_save = 0
                self.save(async_mode=True)
        return added

    def undo_last_mark(self) -> int:
        if not self._mark_sizes:
            return 0
        cnt = self._mark_sizes.pop()
        removed = 0
        while cnt > 0 and self.y_list and self.y_list[-1] > 0.5:
            self.vis_list.pop()
            self.kin_list.pop()
            self.tac_list.pop()
            self.y_list.pop()
            cnt -= 1
            removed += 1
        if removed > 0:
            self.save(async_mode=True)
        return removed

    def status_dict(self) -> Dict[str, object]:
        return {
            "recording": self.recording,
            "ever_used": self.ever_used,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "n_total": self.n_total,
        }


# ----------------------------------------------------------------------------
# Оверлей поверх игры
# ----------------------------------------------------------------------------

class ScreenTargetOverlay:
    """
    Прозрачный click-through оверлей вокруг прицела:
      • скобки широкого поля зрения и центральной фовеи;
      • нейросетевой хитбокс цели + проценты (цель / удар);
      • вспышка и хитмаркер при ударе, плашка счёта.
    """

    PAD_X = 24
    PAD_TOP = 30
    PAD_BOT = 58

    def __init__(self, root: tk.Tk):
        self.root = root
        self.box = 480
        self.win: Optional[tk.Toplevel] = None
        self.canvas: Optional[tk.Canvas] = None
        self.excluded_from_capture = False
        self.visible = False

    def set_box(self, box: int) -> None:
        if box != self.box:
            was_visible = self.visible
            self.destroy()
            self.box = box
            if was_visible:
                self.show()

    def _ensure_window(self) -> None:
        if self.win is not None and self.win.winfo_exists():
            return
        width = self.box + self.PAD_X * 2
        height = self.box + self.PAD_TOP + self.PAD_BOT
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        if IS_WINDOWS:
            try:
                win.attributes("-transparentcolor", OVERLAY_KEY_COLOR)
            except tk.TclError:
                pass
        win.configure(bg=OVERLAY_KEY_COLOR)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = (sw - width) // 2
        y = (sh - self.box) // 2 - self.PAD_TOP
        win.geometry(f"{width}x{height}+{x}+{y}")
        canvas = tk.Canvas(win, width=width, height=height, bg=OVERLAY_KEY_COLOR, highlightthickness=0, bd=0)
        canvas.pack()
        self.win, self.canvas = win, canvas
        self.excluded_from_capture = make_window_clickthrough_overlay(win)

    def show(self) -> None:
        self._ensure_window()
        if self.win is not None and self.win.winfo_exists():
            self.win.deiconify()
            self.win.lift()
            self.visible = True

    def hide(self) -> None:
        if self.win is not None and self.win.winfo_exists():
            self.win.withdraw()
        self.visible = False

    def destroy(self) -> None:
        if self.win is not None and self.win.winfo_exists():
            try:
                self.win.destroy()
            except tk.TclError:
                pass
        self.win = None
        self.canvas = None
        self.visible = False

    @staticmethod
    def _corners(c: tk.Canvas, x: int, y: int, s: int, ln: int, col: str, w: int) -> None:
        for (px, py, dx, dy) in ((x, y, 1, 1), (x + s, y, -1, 1), (x, y + s, 1, -1), (x + s, y + s, -1, -1)):
            c.create_line(px, py, px + dx * ln, py, fill=col, width=w)
            c.create_line(px, py, px, py + dy * ln, fill=col, width=w)

    def render(
        self,
        bbox: Optional[Tuple[float, float, float, float]],
        st: Dict[str, float],
        active: bool,
        flash_kind: Optional[str],
        flash_alpha: float,
        stats: Dict[str, float],
        hud_overlap: bool,
        flank_alert: Optional[Tuple[str, float, float, float]] = None,
    ) -> None:
        if not self.visible or self.canvas is None or self.win is None or not self.win.winfo_exists():
            return
        c = self.canvas
        c.delete("all")
        ox, oy, bs = self.PAD_X, self.PAD_TOP, self.box
        cx, cy = ox + bs // 2, oy + bs // 2
        fs = bs // 2
        fx, fy = ox + bs // 4, oy + bs // 4

        outer = "#ef4444" if hud_overlap else ("#22c55e" if active else "#475569")
        self._corners(c, ox, oy, bs, 20, outer, 1)
        self._corners(c, fx, fy, fs, 14, "#22c55e" if active else "#64748b", 2)

        # Панорамный радар: предупреждение о цели ЗА пределами квадрата (слева/справа/сверху/снизу)
        if flank_alert is not None and not active:
            side, _, _, _ = flank_alert
            r_col = "#c084fc"
            if side == "left":
                c.create_polygon(ox - 16, cy, ox - 4, cy - 12, ox - 4, cy + 12, fill=r_col, outline="#0b1020")
                c.create_rectangle(ox + 4, cy - 10, ox + 92, cy + 10, fill="#0b1020", outline=r_col)
                c.create_text(ox + 48, cy, text="◀ ЦЕЛЬ СЛЕВА", fill=r_col, font=("Segoe UI", 8, "bold"))
            elif side == "right":
                c.create_polygon(ox + bs + 16, cy, ox + bs + 4, cy - 12, ox + bs + 4, cy + 12, fill=r_col, outline="#0b1020")
                c.create_rectangle(ox + bs - 94, cy - 10, ox + bs - 4, cy + 10, fill="#0b1020", outline=r_col)
                c.create_text(ox + bs - 49, cy, text="ЦЕЛЬ СПРАВА ▶", fill=r_col, font=("Segoe UI", 8, "bold"))
            elif side == "top":
                c.create_polygon(cx, oy - 16, cx - 12, oy - 4, cx + 12, oy - 4, fill=r_col, outline="#0b1020")
                c.create_text(cx, oy + 12, text="▲ ЦЕЛЬ СВЕРХУ", fill=r_col, font=("Segoe UI", 8, "bold"))
            else:
                c.create_polygon(cx, oy + bs + 4, cx - 10, oy + bs - 6, cx + 10, oy + bs - 6, fill=r_col, outline="#0b1020")

        if bbox is not None:
            x1, y1 = ox + int(bbox[0] * bs), oy + int(bbox[1] * bs)
            x2, y2 = ox + int(bbox[2] * bs), oy + int(bbox[3] * bs)
            if active:
                col, tag = "#22c55e", f"⚡ УДАР {st['p_strike'] * 100:.0f}%"
            elif st["p_reach"] >= 0.5:
                col, tag = "#f59e0b", f"ЦЕЛЬ {st['p_target'] * 100:.0f}%"
            else:
                col, tag = "#38bdf8", f"МОБ {st['p_entity'] * 100:.0f}%"
            c.create_rectangle(x1, y1, x2, y2, outline=col, width=3 if active else 2)
            mx, ty = (x1 + x2) // 2, max(12, y1 - 11)
            c.create_rectangle(mx - 50, ty - 9, mx + 50, ty + 9, fill="#0b1020", outline=col)
            c.create_text(mx, ty, text=tag, fill=col, font=("Segoe UI", 8, "bold"))

        if flash_alpha > 0.02 and flash_kind is not None:
            col = "#4ade80" if flash_kind in ("hit", "strike", "rec_mark") else (
                "#fbbf24" if flash_kind == "rec_undo" else "#f87171"
            )
            badge = {
                "hit": f"✓ +{HIT_REWARD_POINTS} УГАДАЛ ЗАРАНЕЕ",
                "miss": f"✗ -{FALSE_START_PENALTY} ЛОЖНЫЙ СИГНАЛ",
                "strike": f"⚡ УДАР! {st['p_strike'] * 100:.0f}%",
                "rec_mark": "● МЕТКА УДАРА ЗАПИСАНА (Ё)",
                "rec_undo": "↩ МЕТКА ОТМЕНЕНА (F9)",
            }.get(flash_kind, "")
            r_in, r_out = 7, int(16 + 16 * flash_alpha)
            for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                c.create_line(cx + sx * r_out, cy + sy * r_out, cx + sx * r_in, cy + sy * r_in, fill=col, width=3)
            c.create_oval(cx - r_out - 4, cy - r_out - 4, cx + r_out + 4, cy + r_out + 4, outline=col, width=2)
            c.create_rectangle(cx - 118, oy - 28, cx + 118, oy - 8, fill="#0b1020", outline=col, width=2)
            c.create_text(cx, oy - 18, text=badge, fill=col, font=("Segoe UI", 9, "bold"))

        py1 = oy + bs + 8
        rec_on = bool(stats.get("rec_on", False))
        rec_used = bool(stats.get("rec_used", False))
        border = "#ef4444" if rec_on else ("#22c55e" if active else ("#38bdf8" if bbox is not None else "#334155"))
        c.create_rectangle(cx - 195, py1, cx + 195, py1 + 44, fill="#0b1020", outline=border, width=2 if rec_on else 1)
        if hud_overlap:
            line, scol = "⚠ Окно ИИ перекрывает зону захвата", "#f87171"
        elif rec_on:
            line = f"● REC NPZ [ЛКМ/Ё(`)=удар | F8=пауза | F9=отмена]  ударов:{int(stats.get('rec_pos', 0))} фон:{int(stats.get('rec_neg', 0))}"
            scol = "#f87171"
        elif rec_used:
            line = f"⏸ ПАУЗА NPZ [F8=старт]  собрано: {int(stats.get('rec_pos', 0))} уд. / {int(stats.get('rec_neg', 0))} фон"
            scol = "#fbbf24"
        elif active:
            line, scol = f"● УДАР  цель {st['p_target'] * 100:.0f}%  удар {st['p_strike'] * 100:.0f}%", "#4ade80"
        elif bbox is not None:
            line, scol = f"● ВИЖУ  цель {st['p_target'] * 100:.0f}%  меч {st['p_timing'] * 100:.0f}%", "#38bdf8"
        else:
            line, scol = "● СКАНИРУЮ  [F8 = запись NPZ]", "#cbd5e1"
        c.create_text(cx, py1 + 13, text=line, fill=scol, font=("Segoe UI", 8, "bold"))
        sc = int(stats["score"])
        lock_tag = " 🔒" if stats.get("frozen", 0.0) > 0.5 else ""
        c.create_text(
            cx, py1 + 31,
            text=f"Счёт {sc:+d} | заранее {int(stats['hits'])} | пропуск {int(stats['missed'])} | ложных {int(stats['false'])}{lock_tag}",
            fill="#94a3b8", font=("Segoe UI", 8, "bold"),
        )


# ----------------------------------------------------------------------------
# Приложение
# ----------------------------------------------------------------------------

class PassivePvPObserverApp:
    VIEW_SIZE = 420
    EYE_CANVAS = 144

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Passive PvP Shadow Observer — нейросетевое зрение цели")
        self.root.geometry("940x660")
        self.root.configure(bg="#090d1a")

        # --- Модель ---
        self.model = CombatObserverNet()
        fresh_state = copy.deepcopy(self.model.state_dict())
        pre_state = load_checkpoint_state(PRETRAINED_PATH)
        personal_state = load_checkpoint_state(PERSONAL_PATH)
        if try_load_state(self.model, personal_state):
            status_src = "персональный мозг (адаптирован под тебя)"
            self._base_state = pre_state if pre_state is not None else fresh_state
        elif try_load_state(self.model, pre_state):
            status_src = "базовая нейросеть (pvp_combat_brain.pt)"
            self._base_state = pre_state
        else:
            status_src = "веса не найдены или несовместимы — запусти pretrain_combat.py!"
            self._base_state = fresh_state
        self.model.eval()
        self._set_trainable_params()
        self.opt = self._make_optimizer()
        self._save_lock = threading.Lock()

        # Якоря: размеченные синтетические примеры (удерживают базовую геометрию, не перебивая реальные ошибки)
        self.anchors: Optional[Dict[str, torch.Tensor]] = None
        self.replay: Deque[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]] = deque(maxlen=300)
        self.last_online_learn_t = 0.0
        self.online_updates = 0

        # Запись реального датасета в NPZ (F8 = старт/пауза, F7 = метка удара, F9 = отмена)
        self.recorder = RealDatasetRecorder(DATASET_PATH)
        self.prev_f7_down = False
        self.prev_f8_down = False
        self.prev_f9_down = False
        self._training_npz_busy = False

        # --- Режим и захват ---
        self.mode = "arena"
        self.prev_wide: Optional[np.ndarray] = None
        self.prev_full_screen: Optional[np.ndarray] = None
        self.flank_alert: Optional[Tuple[str, float, float, float]] = None
        self.flank_hold_until = 0.0
        self.prev_tick_t = time.perf_counter() - REF_DT
        self.wide_size = SIM_WIDE_SIZE
        self.root_capture_excluded = False

        # --- Тайминги и ставки ИИ ---
        self.last_player_click_t = time.perf_counter() - 2.0
        self.prev_lmb_down = False
        self.recent_frames: Deque[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=30)
        self.pending_pred: Optional[dict] = None
        self.pending_combo_obs: List[dict] = []
        self.last_pred_resolved_t = 0.0
        self.tk_keys_down: Dict[str, bool] = {"w": False, "a": False, "d": False, "space": False}

        # --- Статистика ---
        self.score = 0
        self.hits_predicted = 0
        self.false_starts = 0
        self.missed_by_ai = 0
        self.lead_times_ms: List[float] = []

        # --- 3D-полигон ---
        self.mob_kind = "zombie"
        self.mob_biome = 0
        self.mob_bg_seed = 17
        self.mob_distractor = "none"
        self.mob_absent_until = 0.0
        self.mob_dist = 5.2
        self.mob_vz = -1.8
        self.mob_x = 0.0
        self.mob_vx = 0.8
        self.aim_x = 0.0
        self.aim_y = 0.0
        self.mob_hurt_until = 0.0
        self.arena_truth_bbox: Optional[Tuple[float, float, float, float]] = None
        self.arena_mouse_xy = (self.VIEW_SIZE // 2, self.VIEW_SIZE // 2)
        self.arena_click_queued = False

        self.tk_view_img: Optional[tk.PhotoImage] = None
        self.tk_eye_img: Optional[tk.PhotoImage] = None
        self.overlay = ScreenTargetOverlay(root)
        self.flash_kind: Optional[str] = None
        self.flash_until = 0.0
        self.flash_duration = 0.35
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui(status_src)
        self._bind_keyboard()
        threading.Thread(target=self._init_anchors, daemon=True).start()
        self._tick()

    # ------------------------------------------------------------------ обучение

    def _set_trainable_params(self) -> None:
        """
        Размораживаем online_adapter, entity_head, reach_head и combo_head:
        убирает математический потолок tanh*2.2, из-за которого уверенность
        не могла упасть даже после десятков неудач на реальной текстуре Minecraft.
        """
        trainable = ("online_adapter", "entity_head", "reach_head", "combo_head")
        for name, p in self.model.named_parameters():
            p.requires_grad = name.startswith(trainable)

    def _make_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            [
                {"params": self.model.online_adapter.parameters(), "lr": 8e-3, "weight_decay": 2e-3},
                {"params": self.model.entity_head.parameters(), "lr": 2.5e-3, "weight_decay": 3e-4},
                {"params": self.model.reach_head.parameters(), "lr": 2.5e-3, "weight_decay": 3e-4},
                {"params": self.model.combo_head.parameters(), "lr": 1e-4, "weight_decay": 6e-4},
            ]
        )

    def _init_anchors(self) -> None:
        self.anchors = generate_combat_pretrain_data(320, seed=77)

    def _add_replay(self, vis, kin, tac, y_entity: float, weight: float, combo: int = -1) -> None:
        self.replay.append((vis, kin, tac, float(y_entity), float(weight), int(combo)))

    def _online_learn_step(self, force: bool = False) -> None:
        if hasattr(self, "freeze_weights_var") and self.freeze_weights_var.get():
            return
        now = time.perf_counter()
        if len(self.replay) < 2:
            return
        if not force and (now - self.last_online_learn_t) < 0.35:
            return
        self.last_online_learn_t = now

        k = min(16, len(self.replay))
        idx = np.random.choice(len(self.replay), size=k, replace=False)
        items = [self.replay[i] for i in idx]
        rv = torch.from_numpy(np.stack([it[0] for it in items]))
        rk = torch.from_numpy(np.stack([it[1] for it in items]))
        rt = torch.from_numpy(np.stack([it[2] for it in items]))
        ry = torch.tensor([it[3] for it in items], dtype=torch.float32)
        rw = torch.tensor([it[4] for it in items], dtype=torch.float32)
        rc = torch.tensor([it[5] for it in items], dtype=torch.long)

        # Лёгкая подмешка (8 якорей с весом 0.30 вместо 40x0.6), чтобы реальные фальстарты реально снижали уверенность!
        if self.anchors is not None:
            a = self.anchors
            ai = torch.randint(0, len(a["vis"]), (8,))
            vis = torch.cat([rv, a["vis"][ai]])
            kin = torch.cat([rk, a["kin"][ai]])
            tac = torch.cat([rt, a["tac"][ai]])
            y_ent = torch.cat([ry, a["y_entity"][ai]])
            y_reach = torch.cat([ry, a["y_reach"][ai]])
            w = torch.cat([rw, torch.full((8,), 0.30)])
            combo = torch.cat([rc, torch.where(a["y_entity"][ai] > 0.5, a["y_combo"][ai], torch.full((8,), -1))])
        else:
            vis, kin, tac, y_ent, y_reach, w, combo = rv, rk, rt, ry, ry, rw, rc

        self.model.zero_grad(set_to_none=True)
        out = self.model(vis, kin, tac)
        l_ent = (F.binary_cross_entropy_with_logits(out["entity_logit"], y_ent, reduction="none") * w).sum() / w.sum()
        l_reach = (F.binary_cross_entropy_with_logits(out["reach_logit"], y_reach, reduction="none") * w).sum() / w.sum()
        m = combo >= 0
        l_combo = F.cross_entropy(out["combo_logits"][m], combo[m]) if bool(m.any()) else out["combo_logits"].sum() * 0.0
        (l_ent + l_reach + 0.25 * l_combo).backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.5)
        self.opt.step()
        self.model.eval()

        self.online_updates += 1
        if self.online_updates % 6 == 0:
            self._save_personal_async()

    def _save_personal_async(self) -> None:
        state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        def _worker() -> None:
            with self._save_lock:
                tmp = PERSONAL_PATH.with_suffix(".pt.tmp")
                try:
                    torch.save({"model_state": state, "arch": "factored_v2"}, tmp)
                    os.replace(tmp, PERSONAL_PATH)
                except Exception:
                    try:
                        if tmp.exists():
                            tmp.unlink()
                    except OSError:
                        pass

        threading.Thread(target=_worker, daemon=True).start()

    def _queue_combo_observation(self, now, vis, kin, tac, w_k, str_k, jmp_k) -> None:
        self.pending_combo_obs.append({
            "t": now, "vis": vis.copy(), "kin": kin.copy(), "tac": tac.copy(),
            "w_at_hit": w_k, "w_released": w_k < 0.5, "saw_jump": jmp_k > 0.5,
            "saw_a": str_k < -0.5, "saw_d": str_k > 0.5,
        })

    def _update_combo_observations(self, now: float, w_k: float, str_k: float, jmp_k: float) -> None:
        if not self.pending_combo_obs:
            return
        remaining, learned = [], False
        for ob in self.pending_combo_obs:
            ob["w_released"] |= w_k < 0.5
            ob["saw_jump"] |= jmp_k > 0.5
            ob["saw_a"] |= str_k < -0.5
            ob["saw_d"] |= str_k > 0.5
            if now - ob["t"] < 0.24:
                remaining.append(ob)
                continue
            if ob["saw_jump"]:
                cls = 3
            elif ob["saw_a"] and not ob["saw_d"]:
                cls = 0
            elif ob["saw_d"] and not ob["saw_a"]:
                cls = 1
            elif ob["w_at_hit"] > 0.5 and ob["w_released"]:
                cls = 2
            else:
                cls = -1
            self._add_replay(ob["vis"], ob["kin"], ob["tac"], 1.0, 1.0, cls)
            learned = True
        self.pending_combo_obs = remaining
        if learned:
            self._online_learn_step()

    # ------------------------------------------------------------------ UI

    def _bind_keyboard(self) -> None:
        self.root.bind("<KeyPress>", lambda e: self._set_key(e, True))
        self.root.bind("<KeyRelease>", lambda e: self._set_key(e, False))

    def _set_key(self, event, down: bool) -> None:
        ks = str(event.keysym).lower()
        if ks in self.tk_keys_down:
            self.tk_keys_down[ks] = down

    def _read_movement_keys(self) -> Tuple[float, float, float]:
        k = self.tk_keys_down
        w = is_key_down(VK_W) or k["w"]
        a = is_key_down(VK_A) or k["a"]
        d = is_key_down(VK_D) or k["d"]
        sp = is_key_down(VK_SPACE) or k["space"]
        return (1.0 if w else 0.0), ((-1.0 if a else 0.0) + (1.0 if d else 0.0)), (1.0 if sp else 0.0)

    def _build_ui(self, status_src: str) -> None:
        bg = "#090d1a"
        top = tk.Frame(self.root, bg=bg)
        top.pack(fill=tk.X, padx=14, pady=(10, 4))
        bcfg = dict(bg="#172240", fg="#e2e8f0", activebackground="#2563eb", activeforeground="#fff",
                    relief=tk.FLAT, padx=12, pady=6, font=("Segoe UI", 9, "bold"), cursor="hand2")
        tk.Button(top, text="⚔️ 3D-полигон", command=lambda: self.set_mode("arena"), **bcfg).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(top, text="🖥️ Живой экран (Minecraft)", command=lambda: self.set_mode("screen"), **bcfg).pack(side=tk.LEFT, padx=6)

        ccfg = dict(bg=bg, fg="#94a3b8", selectcolor="#172240", activebackground=bg, font=("Segoe UI", 9, "bold"))
        self.topmost_var = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="Поверх окон", variable=self.topmost_var,
                       command=lambda: self.root.attributes("-topmost", self.topmost_var.get()), **ccfg).pack(side=tk.LEFT, padx=6)
        self.filter_ui_clicks_var = tk.BooleanVar(value=True)
        tk.Checkbutton(top, text="Фильтр инвентаря", variable=self.filter_ui_clicks_var, **ccfg).pack(side=tk.LEFT, padx=2)
        self.overlay_var = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="🎯 Оверлей", variable=self.overlay_var, command=self._sync_overlay_visibility,
                       bg=bg, fg="#38bdf8", selectcolor="#172240", activebackground=bg,
                       font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Сброс", command=self.reset_brain, **bcfg).pack(side=tk.RIGHT)

        # Вторая строка управления: запись реального датасета NPZ по F8/F7/F9 и офлайн-обучение на нём
        rec_bar = tk.Frame(self.root, bg="#0d1428", padx=10, pady=5)
        rec_bar.pack(fill=tk.X, padx=14, pady=(0, 4))
        self.btn_rec = tk.Button(
            rec_bar, text="⏺ Запись NPZ (F8)", command=self._toggle_npz_recording,
            bg="#1e293b", fg="#f8fafc", activebackground="#dc2626", activeforeground="#fff",
            relief=tk.FLAT, padx=10, pady=4, font=("Segoe UI", 8, "bold"), cursor="hand2",
        )
        self.btn_rec.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_train_npz = tk.Button(
            rec_bar, text="🧠 Обучить на NPZ", command=self._train_on_npz_async,
            bg="#1d4ed8", fg="#ffffff", activebackground="#2563eb", activeforeground="#fff",
            relief=tk.FLAT, padx=10, pady=4, font=("Segoe UI", 8, "bold"), cursor="hand2",
        )
        self.btn_train_npz.pack(side=tk.LEFT, padx=(0, 8))
        self.freeze_weights_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rec_bar, text="🔒 Заморозить веса", variable=self.freeze_weights_var,
            command=self._on_toggle_freeze,
            bg="#0d1428", fg="#fbbf24", selectcolor="#172240", activebackground="#0d1428",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.lbl_npz = tk.Label(
            rec_bar,
            text=self._npz_status_text(),
            bg="#0d1428", fg="#94a3b8", font=("Segoe UI", 8, "bold"), anchor="w",
        )
        self.lbl_npz.pack(side=tk.LEFT, fill=tk.X, expand=True)

        body = tk.Frame(self.root, bg=bg)
        body.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)
        left = tk.Frame(body, bg="#10172b", padx=12, pady=10)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.lbl_mode_title = tk.Label(left, text="", bg="#10172b", fg="#38bdf8", font=("Segoe UI", 9, "bold"),
                                       anchor="w", wraplength=440, justify=tk.LEFT)
        self.lbl_mode_title.pack(fill=tk.X, pady=(0, 8))
        self.view_canvas = tk.Canvas(left, width=self.VIEW_SIZE, height=self.VIEW_SIZE, bg="#060913",
                                     highlightthickness=2, highlightbackground="#1e293b", cursor="none")
        self.view_canvas.pack()
        self.view_canvas.bind("<Motion>", lambda e: setattr(self, "arena_mouse_xy", (int(e.x), int(e.y))))
        self.view_canvas.bind("<ButtonPress-1>", lambda e: setattr(self, "arena_click_queued", True))

        cd = tk.Frame(left, bg="#10172b")
        cd.pack(fill=tk.X, pady=(10, 2))
        tk.Label(cd, text="Заряд меча:", bg="#10172b", fg="#94a3b8", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        self.cd_canvas = tk.Canvas(cd, width=300, height=12, bg="#1e293b", highlightthickness=0)
        self.cd_canvas.pack(side=tk.RIGHT)
        self.cd_bar = self.cd_canvas.create_rectangle(0, 0, 300, 12, fill="#22c55e", outline="")

        self.status_var = tk.StringVar(value=f"Мозг: {status_src}")
        tk.Label(left, textvariable=self.status_var, bg="#10172b", fg="#e2e8f0", font=("Segoe UI", 9, "bold"),
                 anchor="w", wraplength=440, justify=tk.LEFT).pack(fill=tk.X, pady=(6, 0))

        right = tk.Frame(body, width=420, bg="#11182d", padx=16, pady=12)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        right.pack_propagate(False)
        eyes = tk.Frame(right, bg="#11182d")
        eyes.pack(fill=tk.X)
        eb = tk.Frame(eyes, bg="#11182d")
        eb.pack(side=tk.LEFT)
        tk.Label(eb, text="ФОВЕЯ (вход сети)", bg="#11182d", fg="#f8fafc", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(eb, text="R=движение G=текстура B=яркость", bg="#11182d", fg="#94a3b8", font=("Segoe UI", 7)).pack(anchor="w")
        self.eye_canvas = tk.Canvas(eb, width=self.EYE_CANVAS, height=self.EYE_CANVAS, bg="#050811",
                                    highlightthickness=1, highlightbackground="#334155")
        self.eye_canvas.pack(pady=4)

        lb = tk.Frame(eyes, bg="#11182d", padx=12)
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.lamp_frame = tk.Frame(lb, bg="#1e293b", padx=10, pady=14)
        self.lamp_frame.pack(fill=tk.BOTH, expand=True, pady=(18, 4))
        self.lbl_lamp = tk.Label(self.lamp_frame, text="ОЖИДАНИЕ", bg="#1e293b", fg="#94a3b8", font=("Segoe UI", 14, "bold"))
        self.lbl_lamp.pack(expand=True)
        self.lbl_prob = tk.Label(self.lamp_frame, text="", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9, "bold"), justify=tk.CENTER)
        self.lbl_prob.pack()

        self.prob_canvas = tk.Canvas(right, width=380, height=30, bg="#1e293b", highlightthickness=0)
        self.prob_canvas.pack(fill=tk.X, pady=(8, 10))
        self.bar_target = self.prob_canvas.create_rectangle(0, 0, 0, 14, fill="#38bdf8", outline="")
        self.bar_strike = self.prob_canvas.create_rectangle(0, 16, 0, 30, fill="#22c55e", outline="")
        tx = int(380 * STRIKE_THRESHOLD)
        self.prob_canvas.create_line(tx, 16, tx, 30, fill="#f59e0b", width=2)

        sc = tk.Frame(right, bg="#0b1020", padx=12, pady=10)
        sc.pack(fill=tk.X, pady=4)
        self.lbl_score = tk.Label(sc, text="ОЧКИ ИИ: 0", bg="#0b1020", fg="#22d3ee", font=("Segoe UI", 18, "bold"))
        self.lbl_score.pack(anchor="w")
        self.lbl_subscore = tk.Label(sc, text="", bg="#0b1020", fg="#94a3b8", font=("Segoe UI", 8, "bold"))
        self.lbl_subscore.pack(anchor="w", pady=(2, 0))
        self.lbl_lead = tk.Label(sc, text="", bg="#0b1020", fg="#4ade80", font=("Segoe UI", 10, "bold"))
        self.lbl_lead.pack(anchor="w", pady=(6, 0))
        self.lbl_combo = tk.Label(right, text="Комбо после удара: —", bg="#11182d", fg="#c084fc", font=("Segoe UI", 9, "bold"))
        self.lbl_combo.pack(anchor="w", pady=(10, 4))
        self.lbl_event = tk.Label(
            right, bg="#162038", fg="#f8fafc", justify=tk.LEFT, wraplength=375, padx=10, pady=10,
            font=("Segoe UI", 9, "bold"),
            text=(f"Очки даются, только если «УДАР!» горел ≥ {int(MIN_LEAD_SEC * 1000)} мс до твоего клика "
                  f"(+{HIT_REWARD_POINTS}); ложный сигнал −{FALSE_START_PENALTY}."),
        )
        self.lbl_event.pack(fill=tk.X, pady=(8, 4))
        self.set_mode("arena")

    def _sync_overlay_visibility(self) -> None:
        if self.overlay_var.get():
            self.overlay.set_box(self.wide_size if self.mode == "screen" else 480)
            self.overlay.show()
        else:
            self.overlay.hide()

    def _trigger_flash(self, kind: str, duration: float = 0.35) -> None:
        self.flash_kind = kind
        self.flash_duration = max(0.1, duration)
        self.flash_until = time.perf_counter() + self.flash_duration

    def _npz_status_text(self) -> str:
        st = self.recorder.status_dict()
        state = "● REC" if st["recording"] else "⏸ ПАУЗА"
        return (
            f"{state} | F8=старт/пауза · ЛКМ / Ё(`) / бок.мыши=удар · F9=отмена | "
            f"NPZ: {st['n_pos']} уд. / {st['n_neg']} фон"
        )

    def _refresh_npz_ui(self) -> None:
        if hasattr(self, "btn_rec"):
            if self.recorder.recording:
                self.btn_rec.config(text="⏹ Пауза NPZ (F8)", bg="#dc2626", fg="#ffffff")
            else:
                self.btn_rec.config(text="⏺ Запись NPZ (F8)", bg="#1e293b", fg="#f8fafc")
            self.lbl_npz.config(text=self._npz_status_text())

    def _toggle_npz_recording(self) -> None:
        now = time.perf_counter()
        is_on = self.recorder.toggle(now)
        self._refresh_npz_ui()
        if is_on:
            print(f"[NPZ] Запись ВКЛЮЧЕНА -> {DATASET_PATH}", flush=True)
            self.lbl_event.config(
                text="⏺ Запись NPZ ВКЛЮЧЕНА: бей ЛКМ в игре или жми Ё(`) / бок.мыши на видео, F8 — пауза.",
                bg="#7f1d1d",
            )
        else:
            print(f"[NPZ] Пауза -> сохранено {self.recorder.n_pos} уд. / {self.recorder.n_neg} фон в {DATASET_PATH}", flush=True)
            self.lbl_event.config(
                text=f"⏸ Запись NPZ на ПАУЗЕ (сохранено: {self.recorder.n_pos} ударов, {self.recorder.n_neg} фона).",
                bg="#162038",
            )

    def _train_on_npz_async(self) -> None:
        if self._training_npz_busy:
            return
        self.recorder.save(async_mode=False)
        if self.recorder.n_pos < 5 or self.recorder.n_neg < 5:
            self.lbl_event.config(
                text=f"⚠ Мало данных в NPZ ({self.recorder.n_pos} уд., {self.recorder.n_neg} фон). Включи F8 и отметь хотя бы 10 ударов через Ё(`).",
                bg="#78350f",
            )
            return
        self._training_npz_busy = True
        self.btn_train_npz.config(state=tk.DISABLED, text="⏳ Обучаю на NPZ...")
        self.lbl_event.config(text="🧠 Обучаю нейросеть на реальных кадрах из real_combat_dataset.npz...", bg="#1e3a8a")

        def _worker() -> None:
            try:
                metrics = train_on_real_npz(DATASET_PATH, PRETRAINED_PATH, PERSONAL_PATH, epochs=22, verbose=False)
                new_state = load_checkpoint_state(PERSONAL_PATH)

                def _finish_ok() -> None:
                    if try_load_state(self.model, new_state):
                        self.model.eval()
                        self._set_trainable_params()
                        self.opt = self._make_optimizer()
                    self._training_npz_busy = False
                    self.btn_train_npz.config(state=tk.NORMAL, text="🧠 Обучить на NPZ")
                    self.lbl_event.config(
                        text=(
                            f"✅ Обучено на реальном NPZ ({int(metrics['n_pos'])} уд. / {int(metrics['n_neg'])} фон)! "
                            f"Точность={metrics['precision']:.0f}%, полнота={metrics['recall']:.0f}%, ложных={metrics['false_alarm']:.1f}%."
                        ),
                        bg="#064e3b",
                    )
                    self.status_var.set("Мозг: обучен на реальных срезах NPZ (pvp_combat_personal_v2.pt)")

                self.root.after(0, _finish_ok)
            except Exception as exc:
                err_msg = str(exc)

                def _finish_err() -> None:
                    self._training_npz_busy = False
                    self.btn_train_npz.config(state=tk.NORMAL, text="🧠 Обучить на NPZ")
                    self.lbl_event.config(text=f"✗ Ошибка обучения на NPZ: {err_msg}", bg="#7f1d1d")

                self.root.after(0, _finish_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_toggle_freeze(self) -> None:
        if self.freeze_weights_var.get():
            self.lbl_event.config(
                text="🔒 Веса ЗАМОРОЖЕНЫ: чистый просмотр работы сети (онлайн-обучение и перезапись .pt отключены).",
                bg="#78350f",
            )
        else:
            self.lbl_event.config(
                text="🔓 Веса разморожены: онлайн-адаптация снова активна.",
                bg="#162038",
            )

    def _on_close(self) -> None:
        self.recorder.save(async_mode=False)
        if self.online_updates > 0 and not self.freeze_weights_var.get():
            try:
                torch.save({"model_state": self.model.state_dict(), "arch": "factored_v2"}, PERSONAL_PATH)
            except Exception:
                pass
        self.overlay.destroy()
        self.root.destroy()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.prev_wide = None
        self.pending_pred = None
        if mode == "arena":
            self.wide_size = SIM_WIDE_SIZE
            self.overlay_var.set(False)
            self._sync_overlay_visibility()
            self.lbl_mode_title.config(
                text=f"3D-ПОЛИГОН: 8 типов мобов, 4 биома, Луна/цветы/деревья/стены. Наводи прицел на моба и бей ЛКМ в радиусе ≤ {REACH_BLOCKS:.2f} бл."
            )
            self.status_var.set("Режим: 3D-полигон. Серая пунктирная рамка — истинный хитбокс, цветная — предсказание сети.")
        else:
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            self.wide_size, fovea = get_screen_capture_sizes(sw, sh)
            self.root_capture_excluded = exclude_window_from_capture(self.root)
            self.overlay_var.set(True)
            self._sync_overlay_visibility()
            note = ("окна ИИ скрыты от захвата" if self.root_capture_excluded
                    else "сдвинь окно ИИ из центра экрана")
            self.lbl_mode_title.config(
                text=f"ЖИВОЙ ЭКРАН: широкое поле {self.wide_size}×{self.wide_size}, фовея {fovea}×{fovea}. Дерись сам — ИИ только смотрит и учится."
            )
            self.status_var.set(f"Режим: живой экран (0% кликов за тебя; {note}).")

    # ------------------------------------------------------------------ источники кадров

    def _respawn_scene(self, now: float) -> None:
        rng = np.random
        self.mob_kind = MOB_ARCHETYPES[int(rng.randint(0, len(MOB_ARCHETYPES)))]
        self.mob_biome = int(rng.randint(0, 4))
        self.mob_bg_seed = int(rng.randint(1, 500))
        self.mob_distractor = DISTRACTORS[int(rng.randint(0, len(DISTRACTORS)))] if rng.random() < 0.55 else "none"
        if self.mob_distractor == "moon" and self.mob_biome == 2:
            self.mob_biome = 1
        self.mob_x = float(rng.uniform(-0.5, 0.5))
        if rng.random() < 0.22:  # периодически моба нет вообще — проверка ложных тревог на Луне/цветах
            self.mob_absent_until = now + float(rng.uniform(2.5, 4.5))
            if self.mob_distractor == "none":
                self.mob_distractor = "moon" if self.mob_biome == 1 else "flower"

    def _step_arena_world(self, dt: float):
        now = time.perf_counter()
        half = self.VIEW_SIZE / 2.0
        mx, my = self.arena_mouse_xy
        self.aim_x = (mx - half) / half
        self.aim_y = (my - half) / half

        self.mob_dist += self.mob_vz * dt
        self.mob_x += self.mob_vx * dt
        if self.mob_dist < 1.85:
            self.mob_dist = 1.85
            self.mob_vz = float(np.random.uniform(0.9, 2.2))
        elif self.mob_dist > 6.4:
            self.mob_dist = 6.4
            self.mob_vz = -float(np.random.uniform(1.6, 2.8))
            self._respawn_scene(now)
        elif np.random.random() < 0.9 * dt:
            self.mob_vz = -abs(self.mob_vz) if self.mob_dist > 3.5 else self.mob_vz
        if abs(self.mob_x) > 0.78:
            self.mob_vx = -math.copysign(float(np.random.uniform(0.55, 1.15)), self.mob_x)
        elif np.random.random() < 1.2 * dt:
            self.mob_vx = float(np.random.uniform(-1.1, 1.1))

        off_x = self.mob_x - self.aim_x
        off_y = -0.02 - self.aim_y
        absent = now < self.mob_absent_until
        dist_for_render = 40.0 if absent else self.mob_dist
        in_hurt = now < self.mob_hurt_until
        rgb, bbox = render_3d_combat_scene(
            dist_for_render, off_x, off_y, mob_kind=self.mob_kind, hurt_flash=in_hurt, size=SIM_WIDE_SIZE,
            biome=self.mob_biome, bg_seed=self.mob_bg_seed, distractor=self.mob_distractor,
        )
        self.arena_truth_bbox = bbox

        clicked = self.arena_click_queued
        self.arena_click_queued = False
        hit_landed = False
        if clicked and bbox is not None and not absent:
            cd_ok = (now - self.last_player_click_t) >= SWORD_COOLDOWN_SEC * (COOLDOWN_READY_RATIO - 0.10)
            on_target = bbox[0] <= 0.5 <= bbox[2] and bbox[1] <= 0.5 <= bbox[3]
            if on_target and self.mob_dist <= REACH_BLOCKS and cd_ok:
                hit_landed = True
                self.mob_hurt_until = now + 0.26
                self.mob_vz = 3.4
        return rgb, clicked, hit_landed

    def _does_hud_overlap_box(self, box) -> bool:
        try:
            if self.root_capture_excluded or self.root.state() != "normal":
                return False
            wx1, wy1 = self.root.winfo_rootx(), self.root.winfo_rooty()
            wx2, wy2 = wx1 + self.root.winfo_width(), wy1 + self.root.winfo_height()
            bx1, by1, bx2, by2 = box
            return wx1 < bx2 and wx2 > bx1 and wy1 < by2 and wy2 > by1
        except Exception:
            return False

    def _grab_live_screen(self):
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        half = self.wide_size // 2
        x1, y1 = max(0, sw // 2 - half), max(0, sh // 2 - half)
        x2, y2 = min(sw, x1 + self.wide_size), min(sh, y1 + self.wide_size)
        box = (x1, y1, x2, y2)
        overlaps = self._does_hud_overlap_box(box)
        try:
            # Единый захват всего экрана: центральный квадрат идёт в нейросеть (100% совместимо с NPZ),
            # а периферия слева/справа кормит панорамный радар раннего обнаружения!
            full = np.asarray(ImageGrab.grab().convert("RGB"), dtype=np.uint8)
            fh, fw = full.shape[:2]
            cx, cy = fw // 2, fh // 2
            cx1, cy1 = max(0, cx - half), max(0, cy - half)
            wide = full[cy1 : cy1 + self.wide_size, cx1 : cx1 + self.wide_size].copy()
            inner_norm = (cx1 / float(fw), cy1 / float(fh), (cx1 + self.wide_size) / float(fw), (cy1 + self.wide_size) / float(fh))
        except Exception:
            return None, None, None, False, False, False, False
        raw, lmb_now = poll_key_edge(VK_LBUTTON, self.prev_lmb_down)
        self.prev_lmb_down = lmb_now
        own_fg = is_own_window_foreground(self.root)
        # Для записи NPZ по ЛКМ игнорируем только клики по окну самого наблюдателя (работает и с видимым курсором!)
        rec_lmb = raw and (not own_fg)
        ignore = own_fg or overlaps
        if self.filter_ui_clicks_var.get() and is_os_cursor_visible():
            ignore = True
        click = raw and not ignore
        charged = (time.perf_counter() - self.last_player_click_t) >= SWORD_COOLDOWN_SEC * 0.72
        return wide, full, inner_norm, click, click and charged, overlaps, rec_lmb

    # ------------------------------------------------------------------ главный цикл

    def _tick(self) -> None:
        t_start = time.perf_counter()
        dt = float(np.clip(t_start - self.prev_tick_t, 0.012, 0.150))
        self.prev_tick_t = t_start
        now = t_start
        w_k, str_k, jmp_k = self._read_movement_keys()
        overlaps = False

        full_screen: Optional[np.ndarray] = None
        inner_norm: Optional[Tuple[float, float, float, float]] = None
        rec_lmb = False

        if self.mode == "arena":
            wide, clicked, lesson_ok = self._step_arena_world(dt)[0:3]
            rec_lmb = clicked
            self.prev_full_screen = None
            self.flank_alert = None
        else:
            wide, full_screen, inner_norm, clicked, lesson_ok, overlaps, rec_lmb = self._grab_live_screen()
            if wide is None:
                self.set_mode("arena")
                self.status_var.set("Экран недоступен — переключено на 3D-полигон.")
                wide, clicked, lesson_ok = self._step_arena_world(dt)[0:3]
                rec_lmb = clicked
            elif full_screen is not None and inner_norm is not None:
                flank = detect_panoramic_flank_target(full_screen, self.prev_full_screen, inner_norm, dt=dt)
                self.prev_full_screen = full_screen
                if flank is not None:
                    self.flank_alert = flank
                    self.flank_hold_until = now + 0.40
                elif now > self.flank_hold_until:
                    self.flank_alert = None

        if self.mode == "screen" and overlaps:
            self.status_var.set("⚠️ Окно ИИ перекрывает зону захвата — сдвинь его (обучение приостановлено).")
            self.pending_pred = None
            self._render_hud(wide, None, None, {"p_entity": 0, "p_reach": 0, "p_target": 0, "p_timing": 0, "p_strike": 0},
                             now - self.last_player_click_t, 0, None, 0.0)
            if self.overlay_var.get():
                self.overlay.render(None, {"p_entity": 0, "p_reach": 0, "p_target": 0, "p_timing": 0, "p_strike": 0},
                                    False, None, 0.0, self._stats(), True)
            self._schedule_next_tick(t_start)
            return

        # 1) Зрение + тактика (кулдаун виден только тактической ветке)
        vis, kin = extract_vision_features(wide, self.prev_wide, dt=dt)
        self.prev_wide = wide
        cd_sec = now - self.last_player_click_t
        cd_ready = float(cd_sec >= SWORD_COOLDOWN_SEC * COOLDOWN_READY_RATIO)
        tac = np.array([cd_ready, min(cd_sec / SWORD_COOLDOWN_SEC, 1.5), w_k, str_k, jmp_k, float(cd_sec < 0.24)], dtype=np.float32)

        self._update_combo_observations(now, w_k, str_k, jmp_k)

        # 2) Нейросеть — единственный источник решения
        with torch.no_grad():
            out = self.model(torch.from_numpy(vis[None]), torch.from_numpy(kin[None]), torch.from_numpy(tac[None]))
        st = {k: float(out[k][0]) for k in ("p_entity", "p_reach", "p_target", "p_timing", "p_strike")}
        bbox = tuple(float(v) for v in out["bbox"][0]) if st["p_entity"] >= ENTITY_VIS_THRESHOLD else None
        best_combo = int(out["combo_logits"][0].argmax())
        self.recent_frames.append((now, vis, kin, tac))

        # 2b) Глобальные горячие клавиши записи реального NPZ (F8=старт/пауза, ЛКМ при REC / Ё(`) / бок.мыши=удар, F9=отмена)
        f8_edge, self.prev_f8_down = poll_key_edge(VK_F8, self.prev_f8_down)
        if f8_edge:
            self._toggle_npz_recording()

        e_edge, e_down = poll_key_edge(VK_OEM_3, self.prev_f7_down)
        xb_edge, xb_down = poll_key_edge(VK_XBUTTON1, self.prev_f7_down)
        mark_by_hotkey = e_edge or xb_edge
        self.prev_f7_down = e_down or xb_down

        if mark_by_hotkey or (self.recorder.recording and rec_lmb):
            added = self.recorder.mark_strike(now, self.recent_frames)
            if added > 0:
                src_tag = "ЛКМ" if (rec_lmb and not mark_by_hotkey) else "Ё"
                print(
                    f"[NPZ] Метка удара [{src_tag}] (+{added} кадра) -> всего {self.recorder.n_pos} уд. / {self.recorder.n_neg} фон",
                    flush=True,
                )
                self._trigger_flash("rec_mark", 0.35)
                self._refresh_npz_ui()
                self.lbl_event.config(
                    text=f"● Метка удара [{src_tag}] (+{added} кадра) | NPZ: {self.recorder.n_pos} уд. / {self.recorder.n_neg} фон.",
                    bg="#064e3b",
                )

        f9_edge, self.prev_f9_down = poll_key_edge(VK_F9, self.prev_f9_down)
        if f9_edge:
            removed = self.recorder.undo_last_mark()
            if removed > 0:
                self._trigger_flash("rec_undo", 0.35)
                self._refresh_npz_ui()
                self.lbl_event.config(
                    text=f"↩ F9: отменена последняя метка (−{removed} кадра) | в NPZ: {self.recorder.n_pos} уд. / {self.recorder.n_neg} фон.",
                    bg="#78350f",
                )

        if self.recorder.recording:
            prev_neg = self.recorder.n_neg
            self.recorder.push_frame(now, vis, kin, tac)
            if self.recorder.n_neg != prev_neg:
                self._refresh_npz_ui()

        # 3) Истечение ставки -> ложный сигнал (полноценный отрицательный пример с весом 1.0!)
        if self.pending_pred is not None and (now - self.pending_pred["t"]) > PRED_MATCH_WINDOW_SEC and not clicked:
            p = self.pending_pred
            self.score -= FALSE_START_PENALTY
            self.false_starts += 1
            self._trigger_flash("miss")
            self._add_replay(p["vis"], p["kin"], p["tac"], 0.0, 1.0)
            self._online_learn_step()
            self.lbl_event.config(text=f"✗ −{FALSE_START_PENALTY}: сигнал без удара (веса снижают уверенность на этом объекте).", bg="#7f1d1d")
            self.pending_pred = None
            self.last_pred_resolved_t = now

        # 4) Клик игрока
        if clicked:
            p = self.pending_pred
            if p is not None and (now - p["t"]) >= MIN_LEAD_SEC:
                lead = (now - p["t"]) * 1000.0
                self.score += HIT_REWARD_POINTS
                self.hits_predicted += 1
                self.lead_times_ms.append(lead)
                self._add_replay(p["vis"], p["kin"], p["tac"], 1.0, 1.0)
                self._queue_combo_observation(now, p["vis"], p["kin"], p["tac"], w_k, str_k, jmp_k)
                self._trigger_flash("hit")
                self.lbl_event.config(text=f"🎯 +{HIT_REWARD_POINTS}: «УДАР!» горел за {lead:.0f} мс до клика (цель {p['p_target'] * 100:.0f}%).", bg="#064e3b")
                self.pending_pred = None
                self.last_pred_resolved_t = now
            elif lesson_ok:
                # ИИ не успел заранее (молчал или сработал одновременно) — очков нет, но урок есть
                self.missed_by_ai += 1
                for tf, fv, fk, ft in reversed(self.recent_frames):
                    if 0.09 <= (now - tf) <= 0.22:
                        self._add_replay(fv, fk, ft, 1.0, 1.0)
                        break
                self._add_replay(vis, kin, tac, 1.0, 1.0)
                self._queue_combo_observation(now, vis, kin, tac, w_k, str_k, jmp_k)
                self._online_learn_step(force=True)
                if p is not None:
                    self.pending_pred = None
                    self.last_pred_resolved_t = now
                self.lbl_event.config(
                    text=f"👀 Ты ударил, а ИИ не опередил (цель {st['p_target'] * 100:.0f}%, удар {st['p_strike'] * 100:.0f}%) — очков нет, учусь.",
                    bg="#3b0764",
                )
            self.last_player_click_t = now

        # 5) Новая ставка ИИ — только по предсказанию, сделанному ДО клика
        if (not clicked and st["p_strike"] >= STRIKE_THRESHOLD and self.pending_pred is None
                and (now - self.last_pred_resolved_t) > 0.25):
            self.pending_pred = {"t": now, "vis": vis, "kin": kin, "tac": tac, "p_target": st["p_target"]}
            self._trigger_flash("strike", 0.32)

        # 6) Отрисовка
        flash_rem = self.flash_until - now
        fa = max(0.0, min(1.0, flash_rem / self.flash_duration)) if flash_rem > 0 else 0.0
        fk = self.flash_kind if fa > 0 else None
        active = st["p_strike"] >= STRIKE_THRESHOLD or self.pending_pred is not None
        self._render_hud(wide, vis, bbox, st, cd_sec, best_combo, fk, fa, active)
        if self.overlay_var.get():
            self.overlay.render(bbox, st, active, fk, fa, self._stats(), False, flank_alert=self.flank_alert)
        self._schedule_next_tick(t_start)

    def _stats(self) -> Dict[str, float]:
        return {
            "score": self.score,
            "hits": self.hits_predicted,
            "missed": self.missed_by_ai,
            "false": self.false_starts,
            "rec_on": 1.0 if self.recorder.recording else 0.0,
            "rec_used": 1.0 if self.recorder.ever_used else 0.0,
            "rec_pos": float(self.recorder.n_pos),
            "rec_neg": float(self.recorder.n_neg),
            "frozen": 1.0 if self.freeze_weights_var.get() else 0.0,
        }

    def _schedule_next_tick(self, t_start: float) -> None:
        elapsed = (time.perf_counter() - t_start) * 1000.0
        self.root.after(max(5, int(round(REF_DT * 1000.0 - elapsed))), self._tick)

    # ------------------------------------------------------------------ отрисовка

    def _render_hud(self, wide, vis, bbox, st, cd_sec, best_combo, flash_kind, flash_alpha, active=False) -> None:
        V = self.VIEW_SIZE
        self.tk_view_img = pil_to_tk(Image.fromarray(wide).resize((V, V), Image.Resampling.NEAREST))
        cv = self.view_canvas
        cv.delete("all")
        cv.create_image(0, 0, image=self.tk_view_img, anchor=tk.NW)
        q1, q3 = V // 4, (V * 3) // 4
        cv.create_rectangle(q1, q1, q3, q3, outline="#475569", dash=(4, 3))

        if self.mode == "arena" and self.arena_truth_bbox is not None:
            t = self.arena_truth_bbox
            cv.create_rectangle(t[0] * V, t[1] * V, t[2] * V, t[3] * V, outline="#9ca3af", dash=(3, 3))
        if bbox is not None:
            col = "#22c55e" if active else ("#f59e0b" if st["p_reach"] >= 0.5 else "#38bdf8")
            x1, y1, x2, y2 = (bbox[0] * V, bbox[1] * V, bbox[2] * V, bbox[3] * V)
            cv.create_rectangle(x1, y1, x2, y2, outline=col, width=3 if active else 2)
            label = f"⚡ УДАР {st['p_strike'] * 100:.0f}%" if active else (
                f"ЦЕЛЬ {st['p_target'] * 100:.0f}%" if st["p_reach"] >= 0.5 else f"МОБ {st['p_entity'] * 100:.0f}%")
            cv.create_text((x1 + x2) / 2, max(12, y1 - 9), text=label, fill=col, font=("Segoe UI", 9, "bold"))

        cx = cy = V // 2
        if flash_alpha > 0.02 and flash_kind:
            mc = "#4ade80" if flash_kind in ("hit", "strike") else "#f87171"
            ro = int(18 + 16 * flash_alpha)
            for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                cv.create_line(cx + sx * ro, cy + sy * ro, cx + sx * 8, cy + sy * 8, fill=mc, width=3)
        cc = "#22c55e" if active else "#f8fafc"
        cv.create_line(cx - 12, cy, cx + 12, cy, fill=cc, width=2)
        cv.create_line(cx, cy - 12, cx, cy + 12, fill=cc, width=2)
        if self.mode == "arena":
            cv.create_text(10, 10, anchor=tk.NW, fill="#4ade80" if self.mob_dist <= REACH_BLOCKS else "#cbd5e1",
                           font=("Segoe UI", 10, "bold"),
                           text=f"{self.mob_kind} · {self.mob_dist:.2f} бл. (удар ≤ {REACH_BLOCKS:.2f}) · {self.mob_distractor}")

        if vis is not None:
            eye = np.stack([np.clip(vis[4], 0, 1), np.clip(vis[3], 0, 1), np.clip(vis[0] * 0.5 + 0.5, 0, 1)], axis=2)
            eye_img = Image.fromarray((eye * 255).astype(np.uint8)).resize((self.EYE_CANVAS, self.EYE_CANVAS), Image.Resampling.NEAREST)
            self.tk_eye_img = pil_to_tk(eye_img)
            self.eye_canvas.delete("all")
            self.eye_canvas.create_image(0, 0, image=self.tk_eye_img, anchor=tk.NW)

        if active:
            self.lamp_frame.config(bg="#15803d")
            self.lbl_lamp.config(text="⚡ ИИ: УДАР!", bg="#15803d", fg="#fff")
            self.lbl_prob.config(bg="#15803d", fg="#dcfce7")
        else:
            self.lamp_frame.config(bg="#1e293b")
            self.lbl_lamp.config(text="ОЖИДАНИЕ", bg="#1e293b", fg="#94a3b8")
            self.lbl_prob.config(bg="#1e293b", fg="#cbd5e1")
        self.lbl_prob.config(text=(f"цель {st['p_target'] * 100:.0f}% · меч {st['p_timing'] * 100:.0f}%\nудар {st['p_strike'] * 100:.0f}%"))
        self.prob_canvas.coords(self.bar_target, 0, 0, int(380 * min(max(st["p_target"], 0), 1)), 14)
        self.prob_canvas.coords(self.bar_strike, 0, 16, int(380 * min(max(st["p_strike"], 0), 1)), 30)

        frac = min(cd_sec / SWORD_COOLDOWN_SEC, 1.0)
        self.cd_canvas.coords(self.cd_bar, 0, 0, int(300 * frac), 12)
        self.cd_canvas.itemconfig(self.cd_bar, fill="#22c55e" if frac >= COOLDOWN_READY_RATIO else "#f59e0b")

        self.lbl_score.config(text=f"ОЧКИ ИИ: {self.score:+d}" if self.score else "ОЧКИ ИИ: 0")
        total = self.hits_predicted + self.missed_by_ai
        early = (self.hits_predicted / total * 100.0) if total else 0.0
        self.lbl_subscore.config(
            text=f"Заранее: {self.hits_predicted} | Не успел: {self.missed_by_ai} | Ложных: {self.false_starts} | Опережение: {early:.0f}%"
        )
        if self.lead_times_ms:
            self.lbl_lead.config(text=f"Среднее упреждение: +{float(np.mean(self.lead_times_ms[-20:])):.0f} мс до клика")
        else:
            self.lbl_lead.config(text="Среднее упреждение: — мс")
        self.lbl_combo.config(text=f"Следующий шаг комбо: {COMBO_NAMES[best_combo]}")

    # ------------------------------------------------------------------ сброс

    def reset_brain(self) -> None:
        try:
            if PERSONAL_PATH.exists():
                PERSONAL_PATH.unlink()
        except OSError:
            pass
        self.model.load_state_dict({k: v.detach().clone() for k, v in self._base_state.items()})
        self.model.eval()
        self._set_trainable_params()
        self.opt = self._make_optimizer()
        self.replay.clear()
        self.recent_frames.clear()
        self.pending_pred = None
        self.pending_combo_obs.clear()
        self.online_updates = 0
        self.score = self.hits_predicted = self.false_starts = self.missed_by_ai = 0
        self.lead_times_ms.clear()
        self.prev_wide = None
        self.lbl_event.config(text="Сброшено: веса, адаптер, буферы и счёт — снова базовая нейросеть.", bg="#162038")


def main() -> None:
    enable_dpi_awareness()
    root = tk.Tk()
    PassivePvPObserverApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
