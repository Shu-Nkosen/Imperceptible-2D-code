# -*- coding: utf-8 -*-
"""主観評価_説明用.pptx に Construction B12 の説明スライドを1枚挿入する。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from R8.subjective_eval.export_construction_b12_explain_fig import (
    DEFAULT_OUT as DEFAULT_FIG,
    export_figure,
)

DEFAULT_PPTX = Path(__file__).resolve().parent / "主観評価_説明用.pptx"
INSERT_BEFORE_TITLE = "説明用メモ（所見）"

TITLE_L = 381000
TITLE_T = 179150
TITLE_W = 11430000
TITLE_H = 1005840
BODY_L = 400000
BULLET_T = 1180000
BULLET_W = 11400000
BULLET_H = 2000000
FIG_L = 400000
FIG_T = 3100000
FIG_W = 11400000
FIG_H = 3800000


def _blank_layout(prs: Presentation):
    for layout in prs.slide_layouts:
        if layout.name == "Blank":
            return layout
    return prs.slide_layouts[min(5, len(prs.slide_layouts) - 1)]


def _slide_title(slide) -> str:
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        if shape.top < 500000 and shape.left < 1000000:
            return shape.text_frame.text.strip()
    return ""


def _insert_slide(prs: Presentation, index: int, layout) -> object:
    slide = prs.slides.add_slide(layout)
    xml_slides = prs.slides._sldIdLst
    slide_ids = list(xml_slides)
    xml_slides.remove(slide_ids[-1])
    xml_slides.insert(index, slide_ids[-1])
    return prs.slides[index]


def _add_title(slide, text: str) -> None:
    box = slide.shapes.add_textbox(TITLE_L, TITLE_T, TITLE_W, TITLE_H)
    tf = box.text_frame
    tf.word_wrap = True
    run = tf.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(26)
    run.font.bold = True


def _add_bullets(slide, lines: list[str]) -> None:
    box = slide.shapes.add_textbox(BODY_L, BULLET_T, BULLET_W, BULLET_H)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.level = 0
        p.space_after = Pt(6)
        for run in p.runs:
            run.font.size = Pt(17)


def _delete_slide(prs: Presentation, index: int) -> None:
    slide_id_list = prs.slides._sldIdLst
    r_id = slide_id_list[index].rId
    prs.part.drop_rel(r_id)
    slide_id_list.remove(slide_id_list[index])


def append_slide(
    pptx_path: Path,
    fig_path: Path,
    *,
    force: bool = False,
) -> None:
    prs = Presentation(str(pptx_path))
    layout = _blank_layout(prs)
    marker = "Construction × B × 強度12"

    for i in range(len(prs.slides) - 1, -1, -1):
        if marker in _slide_title(prs.slides[i]):
            if not force:
                print(f"Skip: slide already exists at index {i} (use --force to replace)")
                return
            _delete_slide(prs, i)

    insert_at = len(prs.slides)
    for i, slide in enumerate(prs.slides):
        if _slide_title(slide) == INSERT_BEFORE_TITLE:
            insert_at = i
            break

    slide = _insert_slide(prs, insert_at, layout)
    _add_title(
        slide,
        "事例：Construction × B × 強度12 — 見えにくいが読める",
    )
    _add_bullets(
        slide,
        [
            "主観：MOS≈4.8（n=13）→ 尺度上「知覚できるが気にならない」付近（不可視に近い）",
            "客観：読取実験と同じ強度12・露光1/125・45–90 Hz で 6条件中5条件が復号成功",
            "理屈：知覚は輝度加重＋ちらつき融合、読取は同期検波で周期成分をSNR向上 — 経路が異なるため両立しうる",
            "補足：本条件では復号の寄与は同期検波中心（差分ペア・時間FFTは0/6）",
        ],
    )
    slide.shapes.add_picture(str(fig_path), FIG_L, FIG_T, width=FIG_W, height=FIG_H)
    prs.save(str(pptx_path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="説明用 pptx に B12 スライド追加")
    p.add_argument("--pptx", type=Path, default=DEFAULT_PPTX)
    p.add_argument("--fig", type=Path, default=DEFAULT_FIG)
    p.add_argument("--summary", type=Path, default=Path(__file__).parent / "results" / "mos_summary.csv")
    p.add_argument(
        "--mid-fast",
        type=Path,
        default=_REPO / "R8" / "analyze_code" / "out_mid_fast_0805",
    )
    p.add_argument("--no-regen-fig", action="store_true")
    p.add_argument("--force", action="store_true", help="既存の同タイトルスライドを置換")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.no_regen_fig:
        export_figure(args.summary.resolve(), args.mid_fast.resolve(), args.fig.resolve())
    append_slide(args.pptx.resolve(), args.fig.resolve(), force=args.force)
    print(f"Updated {args.pptx.resolve()}")


if __name__ == "__main__":
    main()