# -*- coding: utf-8 -*-
"""Construction × B × 強度12：見えにくいが読める — 説明スライド用図。"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from R8.analyze_code.family_labels import jp_family
from R8.subjective_eval.export_decode_pooled_fig import DEFAULT_ROOT as DEFAULT_MID_FAST
from R8.subjective_eval.export_mos_pooled_fig import CH_COLORS, TALK_INTENSITIES
from R8.subjective_eval.mos_summary_io import load_mos_summary

DEFAULT_SUMMARY = Path(__file__).resolve().parent / "results" / "mos_summary.csv"
DEFAULT_OUT = (
    Path(__file__).resolve().parent / "results" / "detail_figs" / "05_construction_b12_case.png"
)

TALK_FAMILIES = ["pair", "accum", "lockin", "fourier"]
TALK_RATES = {45, 60, 90}
TALK_EXP = 125
IMAGE = "hocho"
CHANNEL = "B"
INTENSITY = 12


def _setup_plt() -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_hocho_b_decode(mid_fast_root: Path) -> tuple[dict[str, int], int]:
    """各手法の成功条件数と any4 成功数（6条件）。"""
    cells: dict[tuple[int, int], dict[str, int]] = defaultdict(
        lambda: {f: 0 for f in TALK_FAMILIES}
    )
    inten_s = str(INTENSITY)
    for fam in TALK_FAMILIES:
        for path in mid_fast_root.glob("r*_e125_f*/results_" + fam + ".csv"):
            parts = path.parent.name.split("_")
            rate = int(parts[0][1:])
            exp = int(parts[1][1:])
            if rate not in TALK_RATES or exp != TALK_EXP:
                continue
            fl = int(parts[2][1:])
            with path.open(encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    if (
                        row.get("intensity") != inten_s
                        or row.get("channel") != CHANNEL
                        or row.get("image") != IMAGE
                    ):
                        continue
                    key = (rate, fl)
                    ok = 1 if (row.get("decode_decoded_text") or "").strip() else 0
                    cells[key][fam] = max(cells[key][fam], ok)

    n = len(cells)
    by_fam = {f: sum(1 for k in cells if cells[k][f]) for f in TALK_FAMILIES}
    any_ok = sum(1 for k in cells if any(cells[k][f] for f in TALK_FAMILIES))
    return by_fam, any_ok if n else 0


def load_hocho_b_mos(summary: Path) -> tuple[float, float, float, int]:
    image_rows, _ = load_mos_summary(summary)
    for r in image_rows:
        if r.image == IMAGE and r.channel == CHANNEL and r.intensity == INTENSITY:
            return r.mos, r.ci_low, r.ci_high, r.n
    raise ValueError(f"No MOS row for {IMAGE} {CHANNEL} {INTENSITY}")


def _draw_flow_diagram(ax: plt.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, face="#f5f5f5", edge="#333333"):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            linewidth=1.2,
            edgecolor=edge,
            facecolor=face,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, wrap=True)

    box(
        0.3,
        7.2,
        2.8,
        1.6,
        "埋め込み\nBチャネル ±12\n60 Hz 正/反転",
        face="#e3f2fd",
    )
    box(3.6, 7.2, 2.8, 1.6, "Construction\n（R寄り輝度）", face="#ffebee")
    box(
        0.5,
        4.2,
        4.2,
        2.2,
        "人の知覚\n・空間：輝度加重（Bは相対的に小さい）\n・時間：ちらつき融合（実効～30 Hz）",
        face="#fff8e1",
    )
    box(
        5.0,
        4.2,
        4.5,
        2.2,
        "カメラ＋復号\n・露光 1/125 s，45–90 Hz\n・同期検波で周期成分を抽出",
        face="#e8f5e9",
    )
    box(0.8, 0.8, 3.6, 1.5, "主観 MOS ≈ 4.8\n「気づきにくい」", face="#c8e6c9", edge="#2e7d32")
    box(5.2, 0.8, 3.8, 1.5, "客観 5/6 条件で読取\n（4手法のいずれか）", face="#c8e6c9", edge="#2e7d32")

    for (x0, y0, x1, y1) in [
        (1.7, 7.2, 2.0, 6.4),
        (4.5, 7.2, 5.8, 6.4),
        (2.6, 4.2, 2.4, 2.35),
        (7.2, 4.2, 7.0, 2.35),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.1,
                color="#555555",
            )
        )

    ax.text(
        5.0,
        9.5,
        "知覚と読取は経路が異なる → 両立しうる",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )


def export_figure(summary: Path, mid_fast: Path, out_path: Path) -> None:
    _setup_plt()
    mos, ci_lo, ci_hi, n_mos = load_hocho_b_mos(summary)
    by_fam, any_ok = load_hocho_b_decode(mid_fast)
    n_dec = 6

    fig = plt.figure(figsize=(12.0, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28)

    ax_flow = fig.add_subplot(gs[0, :])
    _draw_flow_diagram(ax_flow)

    ax_mos = fig.add_subplot(gs[1, 0])
    ax_mos.barh([0], [mos], height=0.45, color=CH_COLORS["B"], alpha=0.85)
    ax_mos.errorbar(
        [mos],
        [0],
        xerr=[[mos - ci_lo], [ci_hi - mos]],
        fmt="none",
        ecolor="#111111",
        capsize=6,
        linewidth=2,
    )
    ax_mos.axvline(4.0, color="#888888", linestyle="--", linewidth=1, label="尺度：4＝気にならない")
    ax_mos.set_xlim(1.0, 5.05)
    ax_mos.set_yticks([0])
    ax_mos.set_yticklabels([f"Construction・B・強度{INTENSITY}"])
    ax_mos.set_xlabel("MOS（1〜5）")
    ax_mos.set_title(f"主観評価（n={n_mos}，95%CI）", fontsize=12)
    ax_mos.legend(loc="lower right", fontsize=9, frameon=False)
    ax_mos.text(
        0.02,
        0.08,
        "4.8前後＝「知覚できるが気にならない」側",
        transform=ax_mos.transAxes,
        fontsize=9,
        color="#444444",
    )

    ax_dec = fig.add_subplot(gs[1, 1])
    labels = ["いずれか4手法"] + [jp_family(f) for f in TALK_FAMILIES]
    counts = [any_ok] + [by_fam[f] for f in TALK_FAMILIES]
    colors = ["#37474f"] + ["#78909c", "#5c6bc0", "#2e7d32", "#8d6e63"]
    y = np.arange(len(labels))
    bars = ax_dec.barh(y, counts, height=0.55, color=colors)
    ax_dec.set_xlim(0, n_dec + 0.6)
    ax_dec.set_xticks(range(n_dec + 1))
    ax_dec.set_yticks(y, labels)
    ax_dec.invert_yaxis()
    ax_dec.set_xlabel(f"成功した撮影条件数（/{n_dec}）")
    ax_dec.set_title("読取実験（露光1/125，45–90 Hz×蛍光灯）", fontsize=12)
    for bar, c in zip(bars, counts):
        ax_dec.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{c}/{n_dec}",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    ax_dec.text(
        0.02,
        0.06,
        "※差分ペア・時間FFTは本6条件では0；同期検波が主因",
        transform=ax_dec.transAxes,
        fontsize=8.5,
        color="#555555",
    )

    fig.suptitle(
        "事例：Construction × B × 強度12 — 見えにくいが読める",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Construction B12 説明図 PNG")
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--mid-fast", type=Path, default=DEFAULT_MID_FAST)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    export_figure(args.summary.resolve(), args.mid_fast.resolve(), args.out.resolve())
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()