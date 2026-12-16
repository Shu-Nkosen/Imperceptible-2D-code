# -*- coding: utf-8 -*-
"""4画像プールの復号成功率（色×強度）を発表用PNGに出力する。"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from R8.subjective_eval.export_mos_pooled_fig import CH_COLORS, TALK_INTENSITIES

DEFAULT_ROOT = _REPO / "R8" / "analyze_code" / "out_mid_fast_0805"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "decode_pooled_rgb_slide16.png"

TALK_IMAGES = ["ex", "rice", "hocho", "nagaoka_fireworks"]
TALK_CHANNELS = ["R", "G", "B"]
TALK_FAMILIES = ["pair", "accum", "lockin", "fourier"]
TALK_RATES = {45, 60, 90}
TALK_EXP = 125


@dataclass(frozen=True)
class DecodeRow:
    channel: str
    intensity: int
    n: int
    success: int

    @property
    def pct(self) -> float:
        return 100.0 * self.success / self.n if self.n else 0.0


def load_pooled_decode(mid_fast_root: Path) -> list[DecodeRow]:
    cells: dict[tuple[str, str, str, int, int], dict[str, int]] = defaultdict(
        lambda: {f: 0 for f in TALK_FAMILIES}
    )
    inten_s = {str(i) for i in TALK_INTENSITIES}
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
                    inten = row.get("intensity", "")
                    ch = row.get("channel", "")
                    img = row.get("image", "")
                    if inten not in inten_s or ch not in TALK_CHANNELS or img not in TALK_IMAGES:
                        continue
                    key = (inten, ch, img, rate, fl)
                    ok = 1 if (row.get("decode_decoded_text") or "").strip() else 0
                    cells[key][fam] = max(cells[key][fam], ok)

    out: list[DecodeRow] = []
    for ch in TALK_CHANNELS:
        for inten in TALK_INTENSITIES:
            keys = [k for k in cells if k[0] == str(inten) and k[1] == ch]
            success = sum(1 for k in keys if any(cells[k][f] for f in TALK_FAMILIES))
            out.append(DecodeRow(channel=ch, intensity=inten, n=len(keys), success=success))
    return out


def plot_decode(rows: list[DecodeRow], out_path: Path) -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    by = {(r.channel, r.intensity): r for r in rows}
    x = list(TALK_INTENSITIES)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ch in TALK_CHANNELS:
        ys = [by[(ch, i)].pct for i in x]
        ax.plot(x, ys, "o-", linewidth=2.4, markersize=10, color=CH_COLORS[ch], label=ch)
        for xi, yi in zip(x, ys):
            rec = by[(ch, xi)]
            ax.annotate(
                f"{rec.success}/{rec.n}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 11),
                ha="center",
                fontsize=11,
                fontweight="bold",
                color=CH_COLORS[ch],
            )
    ax.set_xticks(x)
    ax.set_xlabel("強度", fontsize=18)
    ax.set_ylabel("成功率（%）", fontsize=18)
    ax.set_ylim(-2, 88)
    ax.set_xlim(min(x) - 1.5, max(x) + 1.5)
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=16)
    ax.legend(loc="upper left", frameon=False, fontsize=16)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4画像プール復号図を PNG 出力")
    p.add_argument("--mid-fast", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_pooled_decode(args.mid_fast.resolve())
    plot_decode(rows, args.out.resolve())
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()