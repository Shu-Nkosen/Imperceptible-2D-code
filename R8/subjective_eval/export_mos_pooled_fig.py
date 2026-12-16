# -*- coding: utf-8 -*-
"""4画像プールの MOS（色×強度）を発表用PNGに出力する。"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from R8.subjective_eval.experiment import CHANNELS

# 読取実験と揃える（発表では 16 を示さない）
TALK_INTENSITIES = (4, 8, 12)

CH_COLORS = {"R": "#d62828", "G": "#2a9d8f", "B": "#1d3557"}
DEFAULT_SUMMARY = Path(__file__).resolve().parent / "results" / "mos_summary.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "mos_pooled_rgb_slide16.png"


@dataclass(frozen=True)
class MosRow:
    channel: str
    intensity: int
    n: int
    mos: float
    ci_low: float
    ci_high: float


def parse_pooled_section(path: Path) -> list[MosRow]:
    text = path.read_text(encoding="utf-8")
    marker = "色 × 強度（画像をプール）"
    if marker not in text:
        raise ValueError(f"{path}: セクション「{marker}」がありません")
    block = text.split(marker, 1)[1].strip().splitlines()
    rows: list[MosRow] = []
    ci_re = re.compile(r"^(?P<low>[0-9.]+)\.\.(?P<high>[0-9.]+)$")
    for line in block[1:]:
        line = line.strip()
        if not line or line.startswith("保存:"):
            break
        parts = re.split(r"\s+", line)
        if len(parts) < 5:
            continue
        channel, intensity_s, n_s, mos_s, ci_s = parts[:5]
        if channel not in CHANNELS:
            continue
        m = ci_re.match(ci_s)
        if not m:
            continue
        rows.append(
            MosRow(
                channel=channel,
                intensity=int(intensity_s),
                n=int(n_s),
                mos=float(mos_s),
                ci_low=float(m.group("low")),
                ci_high=float(m.group("high")),
            )
        )
    if not rows:
        raise ValueError(f"{path}: プール済み行を読み取れませんでした")
    return rows


def filter_intensities(
    rows: list[MosRow], intensities: tuple[int, ...] = TALK_INTENSITIES
) -> list[MosRow]:
    keep = set(intensities)
    filtered = [r for r in rows if r.intensity in keep]
    missing = keep - {r.intensity for r in filtered}
    if missing:
        raise ValueError(f"MOS データに強度 {sorted(missing)} がありません")
    return filtered


def plot_pooled(
    rows: list[MosRow],
    out_path: Path,
    *,
    intensities: tuple[int, ...] = TALK_INTENSITIES,
) -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rows = filter_intensities(rows, intensities)
    x = list(intensities)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ch in CHANNELS:
        sub = {r.intensity: r for r in rows if r.channel == ch}
        y = [sub[i].mos for i in x]
        yerr_lo = [sub[i].mos - sub[i].ci_low for i in x]
        yerr_hi = [sub[i].ci_high - sub[i].mos for i in x]
        ax.errorbar(
            x,
            y,
            yerr=[yerr_lo, yerr_hi],
            fmt="o-",
            capsize=5,
            linewidth=2.2,
            markersize=9,
            color=CH_COLORS[ch],
            label=ch,
        )
    ax.set_xticks(x)
    ax.set_xlabel("強度", fontsize=18)
    ax.set_ylabel("MOS", fontsize=18)
    ax.set_ylim(1.0, 5.15)
    ax.set_xlim(min(x) - 1.5, max(x) + 1.5)
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=16)
    ax.legend(loc="upper right", frameon=False, fontsize=16, title=None)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="主観 MOS プール図を PNG 出力")
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = parse_pooled_section(args.summary.resolve())
    plot_pooled(rows, args.out.resolve())
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()