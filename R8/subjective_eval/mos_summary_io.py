# -*- coding: utf-8 -*-
"""mos_summary.csv（集計レポート形式）の読み取り。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from R8.subjective_eval.experiment import CHANNELS, IMAGES

CI_RE = re.compile(r"^(?P<low>[0-9.]+)\.\.(?P<high>[0-9.]+)$")


@dataclass(frozen=True)
class MosRow:
    channel: str
    intensity: int
    n: int
    mos: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class MosImageRow(MosRow):
    image: str


def _parse_rows(block_lines: list[str], *, with_image: bool) -> list[MosRow | MosImageRow]:
    rows: list[MosRow | MosImageRow] = []
    for line in block_lines:
        line = line.strip()
        if not line or line.startswith("保存:"):
            break
        parts = re.split(r"\s+", line)
        if with_image:
            if len(parts) < 6:
                continue
            image, channel, intensity_s, n_s, mos_s, ci_s = parts[:6]
            if image not in IMAGES or channel not in CHANNELS:
                continue
        else:
            if len(parts) < 5:
                continue
            channel, intensity_s, n_s, mos_s, ci_s = parts[:5]
            image = ""
            if channel not in CHANNELS:
                continue
        m = CI_RE.match(ci_s)
        if not m:
            continue
        base = dict(
            channel=channel,
            intensity=int(intensity_s),
            n=int(n_s),
            mos=float(mos_s),
            ci_low=float(m.group("low")),
            ci_high=float(m.group("high")),
        )
        if with_image:
            rows.append(MosImageRow(image=image, **base))
        else:
            rows.append(MosRow(**base))
    return rows


def load_mos_summary(path: Path) -> tuple[list[MosImageRow], list[MosRow]]:
    text = path.read_text(encoding="utf-8")
    img_marker = "画像 × 色 × 強度"
    pool_marker = "色 × 強度（画像をプール）"
    if img_marker not in text or pool_marker not in text:
        raise ValueError(f"{path}: 想定フォーマットではありません")
    img_block = text.split(img_marker, 1)[1].split(pool_marker, 1)[0].strip().splitlines()[1:]
    pool_block = text.split(pool_marker, 1)[1].strip().splitlines()[1:]
    image_rows = [r for r in _parse_rows(img_block, with_image=True) if isinstance(r, MosImageRow)]
    pooled_rows = [r for r in _parse_rows(pool_block, with_image=False) if isinstance(r, MosRow)]
    if not image_rows or not pooled_rows:
        raise ValueError(f"{path}: 行が空です")
    return image_rows, pooled_rows