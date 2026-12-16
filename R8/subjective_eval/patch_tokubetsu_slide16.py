# -*- coding: utf-8 -*-
"""特別研究10分パワポ：正本 R8/特別研究発表_10min.pptx の図差し替え。

手直し済みレイアウトが正本（R8/docs/TOKUBETSU_10MIN.md）。既定はスライド16の
2枚の画像だけ更新する。--rewrite-layout は非推奨（旧レイアウトを上書きする）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from R8.subjective_eval.export_decode_pooled_fig import (
    DEFAULT_OUT as DEFAULT_DECODE_OUT,
    DEFAULT_ROOT as MID_FAST_ROOT,
    load_pooled_decode,
    plot_decode,
)
from R8.subjective_eval.export_mos_pooled_fig import (
    DEFAULT_OUT as DEFAULT_MOS_OUT,
    DEFAULT_SUMMARY,
    parse_pooled_section,
    plot_pooled,
)

CANONICAL_PPTX = _REPO / "R8" / "特別研究発表_10min.pptx"

# 正本スライド16の Picture 7 / 8（EMU）— 手直し版から取得
_SLIDE16_FIGURES = (
    {"left": 421444, "top": 2502123, "width": 5562600, "height": 3476625},  # 左・主観
    {"left": 6248400, "top": 2502123, "width": 5562600, "height": 3476625},  # 右・復号
)


def _delete_shape(shape) -> None:
    el = shape._element
    el.getparent().remove(el)


def _pictures_on_slide16(slide) -> list:
    pics = [sh for sh in slide.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE]
    pics.sort(key=lambda s: s.left)
    return pics


def patch_slide16_figures_only(prs: Presentation, mos_fig: Path, decode_fig: Path) -> None:
    if len(prs.slides) < 16:
        raise RuntimeError(f"スライドが16枚未満です: {len(prs.slides)}")
    slide = prs.slides[15]
    pics = _pictures_on_slide16(slide)
    figs = [mos_fig, decode_fig]
    boxes = list(_SLIDE16_FIGURES)

    if len(pics) >= 2:
        for sh in pics[:2]:
            _delete_shape(sh)
    elif len(pics) == 1:
        _delete_shape(pics[0])

    for path, box in zip(figs, boxes):
        slide.shapes.add_picture(
            str(path.resolve()),
            box["left"],
            box["top"],
            width=box["width"],
            height=box["height"],
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="特別研究10min 正本パワポの図更新")
    p.add_argument("--pptx", type=Path, default=CANONICAL_PPTX)
    p.add_argument("--mos-fig", type=Path, default=DEFAULT_MOS_OUT)
    p.add_argument("--decode-fig", type=Path, default=DEFAULT_DECODE_OUT)
    p.add_argument("--summary", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    mos_fig = args.mos_fig.resolve()
    decode_fig = args.decode_fig.resolve()
    summary = (args.summary or DEFAULT_SUMMARY).resolve()
    plot_pooled(parse_pooled_section(summary), mos_fig)
    plot_decode(load_pooled_decode(MID_FAST_ROOT), decode_fig)

    pptx_path = args.pptx.resolve()
    prs = Presentation(str(pptx_path))

    patch_slide16_figures_only(prs, mos_fig, decode_fig)

    try:
        prs.save(str(pptx_path))
        print(f"Updated {pptx_path} (slide 16 figures only)")
    except PermissionError as exc:
        raise SystemExit(
            f"[ERROR] {pptx_path.name} を保存できません。PowerPoint を閉じてから再実行してください。"
        ) from exc


if __name__ == "__main__":
    main()