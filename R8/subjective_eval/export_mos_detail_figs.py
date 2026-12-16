# -*- coding: utf-8 -*-
"""教授説明用：主観 MOS の詳細図を PNG 出力。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from R8.analyze_code.family_labels import IMAGE_JP
from R8.subjective_eval.experiment import CHANNELS, IMAGES, INTENSITIES
from R8.subjective_eval.export_mos_pooled_fig import CH_COLORS
from R8.subjective_eval.mos_summary_io import MosImageRow, MosRow, load_mos_summary

DEFAULT_SUMMARY = Path(__file__).resolve().parent / "results" / "mos_summary.csv"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "detail_figs"

FS_TITLE = 16
FS_LABEL = 14
FS_TICK = 12


def _setup_plt() -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _plot_rgb_lines(ax, rows: list[MosRow], intensities: list[int]) -> None:
    by = {(r.channel, r.intensity): r for r in rows}
    x = intensities
    for ch in CHANNELS:
        ys = [by[(ch, i)].mos for i in x]
        yerr_lo = [by[(ch, i)].mos - by[(ch, i)].ci_low for i in x]
        yerr_hi = [by[(ch, i)].ci_high - by[(ch, i)].mos for i in x]
        ax.errorbar(
            x,
            ys,
            yerr=[yerr_lo, yerr_hi],
            fmt="o-",
            capsize=4,
            linewidth=2.0,
            markersize=8,
            color=CH_COLORS[ch],
            label=ch,
        )
    ax.set_xticks(x)
    ax.set_ylim(1.0, 5.1)
    ax.set_xlim(min(x) - 1.2, max(x) + 1.2)
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=FS_TICK)


def plot_pooled_full(pooled: list[MosRow], out_dir: Path, intensities: list[int]) -> Path:
    rows = [r for r in pooled if r.intensity in intensities]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    _plot_rgb_lines(ax, rows, intensities)
    ax.set_xlabel("変化強度", fontsize=FS_LABEL)
    ax.set_ylabel("MOS", fontsize=FS_LABEL)
    ax.set_title("4画像プール（色×強度）", fontsize=FS_TITLE)
    ax.legend(frameon=False, fontsize=FS_LABEL)
    path = out_dir / f"01_pooled_intensities_{intensities[0]}_{intensities[-1]}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_by_image(
    image_rows: list[MosImageRow], out_dir: Path, intensities: list[int]
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharey=True)
    for ax, img in zip(axes.ravel(), IMAGES):
        sub = [r for r in image_rows if r.image == img and r.intensity in intensities]
        _plot_rgb_lines(ax, sub, intensities)
        ax.set_title(IMAGE_JP.get(img, img), fontsize=FS_TITLE, fontweight="bold")
        ax.set_xlabel("強度", fontsize=FS_TICK)
    axes[0, 0].set_ylabel("MOS", fontsize=FS_LABEL)
    axes[1, 0].set_ylabel("MOS", fontsize=FS_LABEL)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=FS_LABEL)
    fig.suptitle("画像別（色×強度・95%CI）", fontsize=FS_TITLE + 1, y=1.02)
    fig.tight_layout()
    path = out_dir / "02_by_image_rgb.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_heatmap(
    image_rows: list[MosImageRow],
    out_dir: Path,
    intensity: int,
    *,
    stem: str,
    title: str,
) -> Path:
    grid = np.full((len(IMAGES), len(CHANNELS)), np.nan)
    for i, img in enumerate(IMAGES):
        for j, ch in enumerate(CHANNELS):
            for r in image_rows:
                if r.image == img and r.channel == ch and r.intensity == intensity:
                    grid[i, j] = r.mos
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=1.5, vmax=5.0, aspect="auto")
    ax.set_xticks(range(len(CHANNELS)), CHANNELS, fontsize=FS_TICK)
    ax.set_yticks(range(len(IMAGES)), [IMAGE_JP.get(n, n) for n in IMAGES], fontsize=FS_TICK)
    for i in range(len(IMAGES)):
        for j in range(len(CHANNELS)):
            v = grid[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS_LABEL, color="#111")
    ax.set_title(title, fontsize=FS_TITLE)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="MOS")
    fig.tight_layout()
    path = out_dir / stem
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def generate_all(summary: Path, out_dir: Path) -> dict[str, Path]:
    _setup_plt()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_rows, pooled = load_mos_summary(summary)
    all_int = list(INTENSITIES)
    talk_int = [4, 8, 12]
    return {
        "pooled_all": plot_pooled_full(pooled, out_dir, all_int),
        "pooled_412": plot_pooled_full(pooled, out_dir, talk_int),
        "by_image": plot_by_image(image_rows, out_dir, all_int),
        "heat_12": plot_heatmap(
            image_rows,
            out_dir,
            12,
            stem="03_heatmap_i12.png",
            title="強度12・画像×チャネル（MOS）",
        ),
        "heat_8": plot_heatmap(
            image_rows,
            out_dir,
            8,
            stem="04_heatmap_i8.png",
            title="強度8・画像×チャネル（MOS）",
        ),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="主観評価 詳細図PNG")
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = generate_all(args.summary.resolve(), args.out_dir.resolve())
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()