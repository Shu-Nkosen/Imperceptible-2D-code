#!/usr/bin/env python3
"""RGB埋め込みのちらつき主観評価（本実験）。

予備実験 R8/make_movie/visibility_experiment.py は改修しない。
氏名は扱わない。起動のたびに保存先の既存フォルダから P01, P02, … を採番する。

条件: 画像4種 × R/G/B × 強度 4/8/12/16 = 48試行。
提示: 灰色(128) 1秒 → 正/反転の交互表示 3秒（約30Hz）→ 1〜5 のキー（時間制限なし）。
練習 1試行のあと本番。本番24試行後に休憩 1回。Esc または「中断」で中断。

刺激の生成（--out-dir は gen_assets.py のフォルダ基準）:

  python R8/make_movie/gen_assets.py --images rice,nagaoka_fireworks,hocho,ex ^
      --intensities 4,8,12,16 --channels R,G,B --clip-margin 16 ^
      --out-dir ../subjective_eval/assets

起動:

  python R8/subjective_eval/experiment.py
  python R8/subjective_eval/experiment.py --window
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import glfw
import numpy as np
from OpenGL.GL import (
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_BUFFER_BIT,
    GL_LINEAR,
    GL_MODELVIEW,
    GL_NEAREST,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_PROJECTION,
    GL_QUADS,
    GL_RGB,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glClear,
    glClearColor,
    glColor4f,
    glDeleteTextures,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glLoadIdentity,
    glMatrixMode,
    glOrtho,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glVertex2f,
)
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_ASSET_DIR = SCRIPT_DIR / "assets"

IMAGES = ["ex", "rice", "hocho", "nagaoka_fireworks"]
CHANNELS = ["R", "G", "B"]
INTENSITIES = [4, 8, 12, 16]
N_MAIN = len(IMAGES) * len(CHANNELS) * len(INTENSITIES)
BREAK_AFTER = 24

PRACTICE_IMAGE = "rice"
PRACTICE_CHANNEL = "G"
PRACTICE_INTENSITY = 8

ISI_SEC = 1.0
STIM_SEC = 3.0
TARGET_HZ = 60.0
VIEWING_DISTANCE_CM = 50

ISI_GRAY = (128, 128, 128)
BG_DARK = (24, 24, 24)

# ITU-R BT.500 妨害尺度。5 が最も妨害が小さい。
RATING_LABELS = {
    5: "知覚できない",
    4: "知覚できるが気にならない",
    3: "やや気になる",
    2: "気になる",
    1: "非常に気になる",
}

CSV_FIELDS = [
    "participant_id",
    "trial_index",
    "is_practice",
    "image",
    "channel",
    "intensity",
    "rating",
    "rt_ms",
    "t_isi",
    "t_stim",
    "t_response",
    "aborted",
]

ASSET_HELP = (
    "python R8/make_movie/gen_assets.py "
    "--images rice,nagaoka_fireworks,hocho,ex "
    "--intensities 4,8,12,16 --channels R,G,B --clip-margin 16 "
    "--out-dir ../subjective_eval/assets"
)

_winmm = None
_timer_on = False
try:
    _winmm = ctypes.WinDLL("winmm")
except (OSError, AttributeError):
    _winmm = None


def _time_begin() -> None:
    """Raise the Windows timer resolution only while the experiment window is open."""
    global _timer_on
    if _winmm is None or _timer_on:
        return
    try:
        _winmm.timeBeginPeriod(1)
        _timer_on = True
    except OSError:
        pass


def _time_end() -> None:
    global _timer_on
    if _winmm is None or not _timer_on:
        return
    try:
        _winmm.timeEndPeriod(1)
    except OSError:
        pass
    _timer_on = False


@dataclass(frozen=True)
class Trial:
    trial_index: int
    is_practice: bool
    image: str
    channel: str
    intensity: int

    @property
    def normal_name(self) -> str:
        return f"{self.image}_{self.intensity}_normal{self.channel}.png"

    @property
    def inv_name(self) -> str:
        return f"{self.image}_{self.intensity}_inv{self.channel}.png"


def all_conditions() -> list[tuple[str, str, int]]:
    return [
        (image, channel, intensity)
        for image in IMAGES
        for channel in CHANNELS
        for intensity in INTENSITIES
    ]


def build_main_trials(seed: int) -> list[Trial]:
    """Shuffle the 48 conditions. trial_index is the presentation order (1..48)."""
    pool = [
        Trial(0, False, image, channel, intensity)
        for image, channel, intensity in all_conditions()
    ]
    if len(pool) != N_MAIN:
        raise RuntimeError(f"expected {N_MAIN} conditions, got {len(pool)}")
    rng = random.Random(seed)
    rng.shuffle(pool)
    return [
        Trial(
            trial_index=i + 1,
            is_practice=False,
            image=trial.image,
            channel=trial.channel,
            intensity=trial.intensity,
        )
        for i, trial in enumerate(pool)
    ]


def practice_trial() -> Trial:
    return Trial(
        trial_index=0,
        is_practice=True,
        image=PRACTICE_IMAGE,
        channel=PRACTICE_CHANNEL,
        intensity=PRACTICE_INTENSITY,
    )


def session_steps(n_main: int = N_MAIN, break_after: int = BREAK_AFTER) -> list[str]:
    """Presentation order. The break sits strictly between main trials."""
    if not (1 <= break_after < n_main):
        raise ValueError(
            f"break_after must be between 1 and {n_main - 1}, got {break_after}"
        )
    steps = ["start", "practice", "ready"]
    for index in range(1, n_main + 1):
        steps.append(f"trial:{index}")
        if index == break_after:
            steps.append("break")
    steps.append("end")
    return steps


def flicker_hold(monitor_hz: float, target_hz: float = TARGET_HZ) -> tuple[int, float]:
    """Frames to hold each of normal/inv so the alternation is near 30 Hz.

    swap_interval stays 1. hold = round(monitor_hz / 60) copies present_session
    --repeat, so a 60 Hz panel alternates every frame and a 180 Hz panel holds
    each image for 3 frames.
    """
    if monitor_hz <= 0 or target_hz <= 0:
        raise ValueError("refresh rate must be positive")
    hold = max(1, int(round(float(monitor_hz) / float(target_hz))))
    flicker_hz = float(monitor_hz) / (2.0 * hold)
    return hold, flicker_hz


def next_participant_id(results_root: Path) -> str:
    """Next Pnn from existing participant folders. Names are not read."""
    highest = 0
    if results_root.exists():
        for entry in results_root.iterdir():
            if not entry.is_dir():
                continue
            matched = re.fullmatch(r"P(\d+)", entry.name, flags=re.IGNORECASE)
            if matched:
                highest = max(highest, int(matched.group(1)))
    return f"P{highest + 1:02d}"


def rating_lines() -> list[str]:
    return [f"{score}. {RATING_LABELS[score]}" for score in (5, 4, 3, 2, 1)]


def required_asset_names() -> list[str]:
    names: set[str] = set()
    for image, channel, intensity in all_conditions():
        names.add(f"{image}_{intensity}_normal{channel}.png")
        names.add(f"{image}_{intensity}_inv{channel}.png")
    practice = practice_trial()
    names.add(practice.normal_name)
    names.add(practice.inv_name)
    return sorted(names)


def check_assets(asset_dir: Path) -> None:
    missing = [name for name in required_asset_names() if not (asset_dir / name).exists()]
    if not missing:
        return
    preview = "\n  ".join(missing[:12])
    more = f"\n  ... and {len(missing) - 12} more" if len(missing) > 12 else ""
    raise SystemExit(
        "刺激画像が足りません。リポジトリルートで次を実行してください。\n"
        f"  {ASSET_HELP}\n"
        "（--out-dir は gen_assets.py のあるフォルダからの相対パスです）\n"
        f"Missing ({len(missing)}) under {asset_dir}:\n  {preview}{more}"
    )


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def append_rating(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())


def build_session_payload(
    participant_id: str,
    seed: int,
    trials: list[Trial],
    monitor_hz: float,
) -> dict:
    return {
        "participant_id": participant_id,
        "seed": seed,
        "monitor_hz": monitor_hz,
        "target_hz": TARGET_HZ,
        "stim_sec": STIM_SEC,
        "isi_sec": ISI_SEC,
        "scale": {str(score): RATING_LABELS[score] for score in (5, 4, 3, 2, 1)},
        "break_after": BREAK_AFTER,
        "n_main": N_MAIN,
        "viewing_distance_cm": VIEWING_DISTANCE_CM,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "practice_done": False,
        "aborted": False,
        "completed": False,
        "trial_order": [
            {
                "trial_index": trial.trial_index,
                "image": trial.image,
                "channel": trial.channel,
                "intensity": trial.intensity,
            }
            for trial in trials
        ],
    }


def save_session(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def create_session(
    participant_id: str,
    results_root: Path,
    monitor_hz: float,
) -> tuple[dict, list[Trial], Path, Path]:
    if not re.fullmatch(r"P\d+", participant_id):
        raise SystemExit(f"participant id must look like P01, got {participant_id!r}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = results_root / participant_id / stamp
    out.mkdir(parents=True, exist_ok=False)
    session_path = out / "session.json"
    csv_path = out / "ratings.csv"
    seed = random.randrange(0, 2**31 - 1)
    trials = build_main_trials(seed)
    indexes = [trial.trial_index for trial in trials]
    if indexes != list(range(1, N_MAIN + 1)):
        raise RuntimeError("trial indexes are not 1..N_MAIN")
    payload = build_session_payload(participant_id, seed, trials, monitor_hz)
    save_session(session_path, payload)
    print(f"[INFO] 被験者ID: {participant_id}")
    print(f"[INFO] 保存先: {out}")
    return payload, trials, session_path, csv_path


def frames_for_seconds(sec: float, refresh_hz: float) -> int:
    if sec <= 0:
        return 0
    return max(1, int(sec * float(refresh_hz) + 0.5))


# ---------------------------------------------------------------------------
# OpenGL
# ---------------------------------------------------------------------------


def load_texture_from_path(path: Path, size: tuple[int, int] | None = None) -> int:
    img = Image.open(path)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    if size is not None and (img.width, img.height) != size:
        img = img.resize(size, Image.NEAREST)
    data = np.array(img, dtype=np.uint8)
    tex = int(glGenTextures(1))
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    if img.mode == "RGBA":
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, data
        )
    else:
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGB, img.width, img.height, 0, GL_RGB, GL_UNSIGNED_BYTE, data
        )
    return tex


def load_texture_from_rgba(arr: np.ndarray) -> int:
    height, width = arr.shape[:2]
    tex = int(glGenTextures(1))
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, arr)
    return tex


def solid_texture(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> int:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    tex = int(glGenTextures(1))
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_RGB, size[0], size[1], 0, GL_RGB, GL_UNSIGNED_BYTE, arr
    )
    return tex


def draw_fullscreen(tex: int) -> None:
    glClear(GL_COLOR_BUFFER_BIT)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, tex)
    glColor4f(1, 1, 1, 1)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 1)
    glVertex2f(-1, -1)
    glTexCoord2f(1, 1)
    glVertex2f(1, -1)
    glTexCoord2f(1, 0)
    glVertex2f(1, 1)
    glTexCoord2f(0, 0)
    glVertex2f(-1, 1)
    glEnd()
    glDisable(GL_TEXTURE_2D)


def draw_overlay(tex: int) -> None:
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, tex)
    glColor4f(1, 1, 1, 1)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 1)
    glVertex2f(-1, -1)
    glTexCoord2f(1, 1)
    glVertex2f(1, -1)
    glTexCoord2f(1, 0)
    glVertex2f(1, 1)
    glTexCoord2f(0, 0)
    glVertex2f(-1, 1)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    glDisable(GL_BLEND)


def setup_ortho() -> None:
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(-1, 1, -1, 1, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()


def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def abort_hit_box(width: int, height: int) -> tuple[int, int, int, int]:
    del height
    return width - 160, 16, width - 24, 64


def make_hud(
    width: int,
    height: int,
    *,
    progress: str,
    show_abort: bool,
    title: str = "",
    id_text: str = "",
    body_lines: Optional[list[str]] = None,
    footer: str = "",
) -> np.ndarray:
    """Fullscreen text overlay. Stimulus identity is never drawn."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    compact = height < 900
    font_sm = _font(18 if compact else 22)
    font_md = _font(22 if compact else 28)
    font_lg = _font(30 if compact else 36)
    font_id = _font(56 if compact else 88)
    line_gap = 26 if compact else 36
    blank_gap = 10 if compact else 16
    id_gap = 70 if compact else 108
    title_gap = 40 if compact else 56
    label_gap = 26 if compact else 36
    footer_y = height - (48 if compact else 64)

    def _draw_abort() -> None:
        if not show_abort:
            return
        x0, y0, x1, y1 = abort_hit_box(width, height)
        draw.rectangle((x0, y0, x1, y1), fill=(60, 60, 60, 230), outline=(220, 220, 220, 230))
        draw.text(((x0 + x1) / 2, y0 + 8), "中断", fill=(255, 255, 255, 255), font=font_md, anchor="mt")

    if title or id_text or body_lines:
        draw.rectangle((0, 0, width, height), fill=(16, 16, 16, 235))
        y = 20 if compact else 28
        if title:
            draw.text((width / 2, y), title, fill=(255, 255, 255, 255), font=font_lg, anchor="mt")
            y += title_gap
        if id_text:
            draw.text((width / 2, y), "被験者ID", fill=(180, 210, 255, 255), font=font_md, anchor="mt")
            y += label_gap
            draw.text((width / 2, y), id_text, fill=(255, 255, 255, 255), font=font_id, anchor="mt")
            y += id_gap
        for line in body_lines or []:
            if line == "":
                y += blank_gap
                continue
            draw.text((width / 2, y), line, fill=(230, 230, 230, 255), font=font_md, anchor="mt")
            y += line_gap
        if footer:
            draw.text(
                (width / 2, footer_y),
                footer,
                fill=(190, 220, 255, 255),
                font=font_md,
                anchor="mt",
            )
    _draw_abort()
    if progress:
        draw.rectangle((12, 12, 280, 56), fill=(0, 0, 0, 170))
        draw.text((24, 18), progress, fill=(255, 255, 255, 240), font=font_sm)
    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class ExperimentApp:
    def __init__(self, asset_dir: Path, window_mode: bool = False) -> None:
        self.asset_dir = asset_dir
        self.window_mode = window_mode
        self.participant_id = ""
        self.window = None
        self.width = 1920
        self.height = 1080
        self.monitor_hz = float(TARGET_HZ)
        self.hold_frames = 1
        self.flicker_hz = 30.0
        self.tex_cache: dict[str, int] = {}
        self.tex_gray = 0
        self.tex_dark = 0
        self.hud_tex: Optional[int] = None
        self.hud_key: Optional[tuple] = None
        self.abort_requested = False
        self.enter_pressed = False
        self.accept_rating = False
        self.rating_key: Optional[int] = None
        self.mouse_clicked = False
        self.mouse_xy = (0.0, 0.0)
        self.session: dict = {}
        self.session_path = Path()
        self.csv_path = Path()
        self.main_trials: list[Trial] = []
        self._fps_logged = False
        self._glfw_ready = False

    def _on_key(self, window, key, scancode, action, mods) -> None:  # noqa: ARG002
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            self.abort_requested = True
            return
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            self.enter_pressed = True
            return
        if not self.accept_rating:
            return
        mapping = {
            glfw.KEY_1: 1,
            glfw.KEY_2: 2,
            glfw.KEY_3: 3,
            glfw.KEY_4: 4,
            glfw.KEY_5: 5,
            glfw.KEY_KP_1: 1,
            glfw.KEY_KP_2: 2,
            glfw.KEY_KP_3: 3,
            glfw.KEY_KP_4: 4,
            glfw.KEY_KP_5: 5,
        }
        if key in mapping:
            self.rating_key = mapping[key]

    def _on_mouse(self, window, button, action, mods) -> None:  # noqa: ARG002
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self.mouse_clicked = True
            self.mouse_xy = glfw.get_cursor_pos(window)

    def _check_abort_click(self) -> bool:
        if not self.mouse_clicked:
            return False
        self.mouse_clicked = False
        x, y = self.mouse_xy
        x0, y0, x1, y1 = abort_hit_box(self.width, self.height)
        return x0 <= x <= x1 and y0 <= y <= y1

    def _ensure_pair(self, trial: Trial) -> tuple[int, int]:
        size = (self.width, self.height)
        for name in (trial.normal_name, trial.inv_name):
            if name not in self.tex_cache:
                self.tex_cache[name] = load_texture_from_path(self.asset_dir / name, size)
        return self.tex_cache[trial.normal_name], self.tex_cache[trial.inv_name]

    def _set_hud(self, **kwargs) -> None:
        packed = []
        for key, value in sorted(kwargs.items()):
            if isinstance(value, list):
                packed.append((key, tuple(value)))
            else:
                packed.append((key, value))
        key_t = tuple(packed)
        if key_t == self.hud_key and self.hud_tex is not None:
            return
        arr = make_hud(self.width, self.height, **kwargs)
        if self.hud_tex is not None:
            glDeleteTextures([self.hud_tex])
        self.hud_tex = load_texture_from_rgba(arr)
        self.hud_key = key_t

    def _frame(self, base_tex: int) -> None:
        draw_fullscreen(base_tex)
        if self.hud_tex is not None:
            draw_overlay(self.hud_tex)
        glfw.swap_buffers(self.window)
        glfw.poll_events()
        if self._check_abort_click():
            self.abort_requested = True

    def _present_texture(self, tex: int) -> None:
        draw_fullscreen(tex)
        if self.hud_tex is not None:
            draw_overlay(self.hud_tex)
        glfw.swap_buffers(self.window)
        glfw.poll_events()
        if self._check_abort_click():
            self.abort_requested = True

    def _present_frames(
        self,
        pair: tuple[int, int],
        n_frames: int,
        *,
        measure_fps: bool = False,
    ) -> bool:
        hold = max(1, int(self.hold_frames))
        measure_n = min(60, n_frames) if measure_fps and not self._fps_logged else 0
        t0 = time.perf_counter()
        normal_tex, inv_tex = pair
        for frame in range(n_frames):
            if glfw.window_should_close(self.window) or self.abort_requested:
                return False
            tex = inv_tex if ((frame // hold) & 1) else normal_tex
            self._present_texture(tex)
            if measure_n and frame + 1 == measure_n:
                elapsed = time.perf_counter() - t0
                if elapsed > 0:
                    hz = measure_n / elapsed
                    print(f"[INFO] present ~{hz:.1f} Hz (monitor {self.monitor_hz:.1f} Hz)")
                    tolerance = max(3.0, 0.08 * self.monitor_hz)
                    if abs(hz - self.monitor_hz) > tolerance:
                        print(
                            "[WARN] 表示レートがモニタのリフレッシュからずれています。"
                            "全画面・vsync・OSのリフレッシュ設定を確認してください。"
                        )
                    self._fps_logged = True
        return not self.abort_requested and not glfw.window_should_close(self.window)

    def init_gl(self) -> None:
        _time_begin()
        if not glfw.init():
            raise SystemExit("GLFW initialization failed")
        self._glfw_ready = True
        monitor = glfw.get_primary_monitor()
        mode = glfw.get_video_mode(monitor)
        self.width = int(mode.size.width)
        self.height = int(mode.size.height)
        self.monitor_hz = float(mode.refresh_rate) if mode.refresh_rate else float(TARGET_HZ)
        self.hold_frames, self.flicker_hz = flicker_hold(self.monitor_hz, TARGET_HZ)
        print(f"[INFO] monitor {self.width}x{self.height} @ {self.monitor_hz:.1f} Hz")
        print(
            f"[INFO] swap_interval=1 hold={self.hold_frames} => "
            f"flicker ~{self.flicker_hz:.1f} Hz (target 30 Hz)"
        )
        if abs(self.monitor_hz - TARGET_HZ) > 1.5:
            print(
                f"[WARN] OSのリフレッシュレートは {self.monitor_hz:.0f} Hz です。"
                f"各画像を {self.hold_frames} フレーム保持し、点滅は約 {self.flicker_hz:.1f} Hz です。"
                "本実験は 60 Hz ディスプレイを想定しています。"
            )
        if abs(self.flicker_hz - 30.0) > 1.5:
            print(
                f"[WARN] 点滅が 30 Hz からずれています（約 {self.flicker_hz:.1f} Hz）。"
                "OSのリフレッシュを 60 Hz、または 60 の倍数にしてください。"
            )

        glfw.window_hint(glfw.RED_BITS, int(mode.bits.red) if mode else 8)
        glfw.window_hint(glfw.GREEN_BITS, int(mode.bits.green) if mode else 8)
        glfw.window_hint(glfw.BLUE_BITS, int(mode.bits.blue) if mode else 8)
        glfw.window_hint(glfw.REFRESH_RATE, int(self.monitor_hz))
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        if self.window_mode:
            self.width = min(1280, self.width)
            self.height = min(720, self.height)
            self.window = glfw.create_window(
                self.width, self.height, "ちらつき評定（本実験）", None, None
            )
        else:
            self.window = glfw.create_window(
                self.width, self.height, "ちらつき評定（本実験）", monitor, None
            )
        if not self.window:
            raise SystemExit("Window creation failed")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_mouse_button_callback(self.window, self._on_mouse)
        glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_NORMAL)
        glClearColor(0, 0, 0, 1)
        setup_ortho()
        self.tex_gray = solid_texture(ISI_GRAY)
        self.tex_dark = solid_texture(BG_DARK)
        print(
            f"[INFO] present frames: ISI={frames_for_seconds(ISI_SEC, self.monitor_hz)} "
            f"stim={frames_for_seconds(STIM_SEC, self.monitor_hz)} "
            f"(@ {self.monitor_hz:.1f} Hz vsync, hold={self.hold_frames})"
        )

    def shutdown(self) -> None:
        if self._glfw_ready and self.window is not None:
            for tex in list(self.tex_cache.values()):
                try:
                    glDeleteTextures([tex])
                except Exception:
                    pass
            for tex in (self.tex_gray, self.tex_dark, self.hud_tex):
                if tex:
                    try:
                        glDeleteTextures([tex])
                    except Exception:
                        pass
            glfw.destroy_window(self.window)
            self.window = None
        if self._glfw_ready:
            glfw.terminate()
            self._glfw_ready = False
        _time_end()

    def _arm_keys(self) -> None:
        self.enter_pressed = False
        self.abort_requested = False
        self.accept_rating = False
        self.rating_key = None
        self.mouse_clicked = False

    def _wait_screen(self, **hud) -> bool:
        """Return False when the observer aborts or the window closes."""
        self._arm_keys()
        self._set_hud(**hud)
        while not glfw.window_should_close(self.window):
            self._frame(self.tex_dark)
            if self.abort_requested:
                return False
            if self.enter_pressed:
                return True
        return False

    def _append_row(
        self,
        trial: Trial,
        *,
        rating: object,
        rt_ms: object,
        t_isi: str,
        t_stim: str,
        t_response: str,
        aborted: int,
    ) -> None:
        append_rating(
            self.csv_path,
            {
                "participant_id": self.participant_id,
                "trial_index": trial.trial_index,
                "is_practice": int(trial.is_practice),
                "image": trial.image,
                "channel": trial.channel,
                "intensity": trial.intensity,
                "rating": "" if rating is None else rating,
                "rt_ms": "" if rt_ms is None else rt_ms,
                "t_isi": t_isi,
                "t_stim": t_stim,
                "t_response": t_response,
                "aborted": aborted,
            },
        )

    def _show_start(self) -> bool:
        body = [
            "このIDを紙の対応表に記入してください。",
            "氏名はこのプログラムには入力しません。",
            "",
            "これから画像が点滅します。",
            "ちらつきの気になり方を、1〜5 のキーで答えてください。",
            "",
            *rating_lines(),
            "",
            f"最初に練習が 1 回あり、そのあと本番（{N_MAIN}試行）です。",
            "各試行は灰色1秒 → 刺激3秒 → 画面が切り替わってから 1〜5。",
            f"本番 {BREAK_AFTER} 試行のあと、休憩が 1 回あります。",
            f"視聴距離は約{VIEWING_DISTANCE_CM}cmです。",
            "右上「中断」または Esc でいつでも中断できます。",
        ]
        return self._wait_screen(
            progress="",
            show_abort=True,
            title="ちらつき評定",
            id_text=self.participant_id,
            body_lines=body,
            footer="Enter で開始",
        )

    def _show_main_ready(self) -> bool:
        return self._wait_screen(
            progress="",
            show_abort=True,
            title="本番を始めます",
            id_text="",
            body_lines=[
                "練習は終わりです。ここからが本番です。",
                f"本番は {N_MAIN} 試行です。{BREAK_AFTER} 試行のあと休憩に入ります。",
                "",
                "灰色1秒 → 刺激3秒 → 画面が切り替わってから 1〜5。",
            ],
            footer="Enter で本番開始",
        )

    def _show_break(self) -> bool:
        return self._wait_screen(
            progress=f"{BREAK_AFTER}/{N_MAIN}",
            show_abort=True,
            title="休憩",
            id_text="",
            body_lines=[
                f"{BREAK_AFTER} 試行が終わりました。休憩してください。",
                f"残りは {N_MAIN - BREAK_AFTER} 試行です。",
                "準備ができたら Enter で再開します。",
            ],
            footer="Enter で再開",
        )

    def _show_end(self) -> None:
        self._arm_keys()
        self._set_hud(
            progress="完了",
            show_abort=False,
            title="ご協力ありがとうございました",
            id_text=self.participant_id,
            body_lines=[
                "このIDを紙の対応表と照合してください。",
                "Enter または Esc で終了します。",
            ],
            footer="",
        )
        while not glfw.window_should_close(self.window):
            self._frame(self.tex_dark)
            if self.enter_pressed or self.abort_requested:
                return

    def _run_trial(self, trial: Trial, progress: str) -> bool:
        normal_tex, inv_tex = self._ensure_pair(trial)
        self._arm_keys()
        t_isi = ""
        t_stim = ""

        def fail() -> bool:
            self._append_row(
                trial,
                rating=None,
                rt_ms=None,
                t_isi=t_isi,
                t_stim=t_stim,
                t_response="",
                aborted=1,
            )
            return False

        isi_frames = frames_for_seconds(ISI_SEC, self.monitor_hz)
        stim_frames = frames_for_seconds(STIM_SEC, self.monitor_hz)
        self._set_hud(progress=progress, show_abort=True, title="", id_text="", body_lines=None, footer="")
        t_isi = _now_iso()
        for _ in range(isi_frames):
            if glfw.window_should_close(self.window) or self.abort_requested:
                return fail()
            self._frame(self.tex_gray)
        if glfw.window_should_close(self.window) or self.abort_requested:
            return fail()

        self.rating_key = None
        self.accept_rating = False
        self._set_hud(progress="", show_abort=True, title="", id_text="", body_lines=None, footer="")
        t_stim = _now_iso()
        if not self._present_frames((normal_tex, inv_tex), stim_frames, measure_fps=True):
            return fail()

        self._set_hud(
            progress=progress,
            show_abort=True,
            title="ちらつきの気になり方",
            id_text="",
            body_lines=[
                "ちらつきは、どのくらい気になりましたか。",
                "1〜5 のキーで答えてください。",
                "",
                *rating_lines(),
            ],
            footer="1〜5 のキーで回答",
        )
        self.rating_key = None
        self.accept_rating = True
        t_rate_start = time.perf_counter()
        while True:
            if glfw.window_should_close(self.window) or self.abort_requested:
                self.accept_rating = False
                return fail()
            self._frame(self.tex_dark)
            if self.rating_key in RATING_LABELS:
                break
        self.accept_rating = False
        if self.rating_key not in RATING_LABELS:
            return fail()
        t_response = _now_iso()
        rt_ms = int(round((time.perf_counter() - t_rate_start) * 1000))
        rating = int(self.rating_key)
        self._append_row(
            trial,
            rating=rating,
            rt_ms=rt_ms,
            t_isi=t_isi,
            t_stim=t_stim,
            t_response=t_response,
            aborted=0,
        )
        return True

    def _abort_session(self) -> None:
        self.session["aborted"] = True
        self.session["completed"] = False
        self.session["aborted_at"] = datetime.now(timezone.utc).isoformat()
        save_session(self.session_path, self.session)
        print(f"[INFO] 中断しました。保存先: {self.csv_path.parent}")
        print("[INFO] 次に起動すると新しいIDで最初から始まります。")

    def _finish_session(self) -> None:
        self.session["completed"] = True
        self.session["aborted"] = False
        self.session["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_session(self.session_path, self.session)

    def run(self) -> None:
        check_assets(self.asset_dir)
        try:
            self.init_gl()
            self.participant_id = next_participant_id(RESULTS_ROOT)
            self.session, self.main_trials, self.session_path, self.csv_path = create_session(
                self.participant_id, RESULTS_ROOT, self.monitor_hz
            )
            self.session["monitor_hz"] = self.monitor_hz
            self.session["swap_interval"] = 1
            self.session["hold_frames"] = self.hold_frames
            self.session["flicker_hz"] = self.flicker_hz
            save_session(self.session_path, self.session)
            by_index = {trial.trial_index: trial for trial in self.main_trials}
            for step in session_steps():
                if step == "start":
                    ok = self._show_start()
                elif step == "practice":
                    ok = self._run_trial(practice_trial(), progress="練習 1/1")
                    if ok:
                        self.session["practice_done"] = True
                        save_session(self.session_path, self.session)
                elif step == "ready":
                    ok = self._show_main_ready()
                elif step == "break":
                    ok = self._show_break()
                elif step.startswith("trial:"):
                    index = int(step.split(":", 1)[1])
                    ok = self._run_trial(by_index[index], progress=f"{index}/{N_MAIN}")
                elif step == "end":
                    self._finish_session()
                    self._show_end()
                    print(f"[INFO] 完了。被験者ID: {self.participant_id}")
                    return
                else:
                    raise RuntimeError(f"unknown step: {step}")
                if not ok:
                    self._abort_session()
                    return
        finally:
            self.shutdown()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RGBちらつき主観評価（本実験、60 Hz）")
    parser.add_argument(
        "--asset-dir",
        type=str,
        default=str(DEFAULT_ASSET_DIR),
        help="normal/inv PNG のディレクトリ（既定: subjective_eval/assets）",
    )
    parser.add_argument(
        "--window",
        action="store_true",
        help="ウィンドウ表示（動作確認用。本番は全画面）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asset_dir = Path(args.asset_dir)
    if not asset_dir.is_absolute():
        asset_dir = (Path.cwd() / asset_dir).resolve()
    ExperimentApp(asset_dir=asset_dir, window_mode=bool(args.window)).run()


if __name__ == "__main__":
    main(sys.argv[1:])
