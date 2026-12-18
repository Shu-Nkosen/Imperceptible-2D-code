# -*- coding: utf-8 -*-
"""教授向け：主観評価結果の詳細説明パワポを生成する。"""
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
    DEFAULT_OUT as B12_FIG,
    export_figure as export_b12_fig,
)
from R8.subjective_eval.export_mos_detail_figs import DEFAULT_OUT_DIR, generate_all
from R8.subjective_eval.experiment import RATING_LABELS

MID_FAST_ROOT = _REPO / "R8" / "analyze_code" / "out_mid_fast_0805"

TEMPLATE = _REPO / "R8" / "特別研究発表_10min.pptx"
DEFAULT_OUT = _REPO / "R8" / "subjective_eval" / "主観評価_教授説明用.pptx"
DEFAULT_SUMMARY = Path(__file__).resolve().parent / "results" / "mos_summary.csv"

TITLE_L = 381000
TITLE_T = 179150
TITLE_W = 11430000
TITLE_H = 1005840
BODY_L = 400000
BODY_T = 1400000
BODY_W = 11400000
FIG_T = 1650000
FIG_H = 4700000


def _blank_layout(prs: Presentation):
    for layout in prs.slide_layouts:
        if layout.name == "Blank":
            return layout
    return prs.slide_layouts[min(5, len(prs.slide_layouts) - 1)]


def _new_presentation() -> tuple[Presentation, object]:
    tpl = Presentation(str(TEMPLATE))
    prs = Presentation()
    prs.slide_width = tpl.slide_width
    prs.slide_height = tpl.slide_height
    return prs, _blank_layout(prs)


def _blank_slide(prs: Presentation, layout) -> object:
    return prs.slides.add_slide(layout)


def _add_title(slide, text: str) -> None:
    box = slide.shapes.add_textbox(TITLE_L, TITLE_T, TITLE_W, TITLE_H)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(28)
    run.font.bold = True


def _add_bullets(
    slide,
    prs: Presentation,
    lines: list[str],
    *,
    top: int = BODY_T,
    size: int = 20,
) -> None:
    height = int(prs.slide_height) - top - 400000
    box = slide.shapes.add_textbox(BODY_L, top, BODY_W, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.level = 0
        p.space_after = Pt(8)
        for run in p.runs:
            run.font.size = Pt(size)


def _add_figure(slide, path: Path, *, top: int = FIG_T, height: int = FIG_H) -> None:
    slide.shapes.add_picture(
        str(path),
        BODY_L,
        top,
        width=BODY_W,
        height=height,
    )


def _add_figure_caption(slide, text: str) -> None:
    box = slide.shapes.add_textbox(BODY_L, 1280000, BODY_W, 320000)
    tf = box.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(16)


def build(summary: Path, fig_dir: Path, out_path: Path) -> None:
    figs = generate_all(summary, fig_dir)
    prs, blank_layout = _new_presentation()

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "RGB埋め込みのちらつき — 主観評価（詳細）")
    _add_bullets(
        s,
        prs,
        [
            "読み取り実験（客観）とは別資料",
            "不可視性の程度を ITU-R BT.500 型の MOS で評価",
            f"データ: {summary.name}（被験者13名・全48条件）",
        ],
        top=2200000,
        size=22,
    )

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "実験概要")
    _add_bullets(
        s,
        prs,
        [
            "条件: 画像4種 × 埋め込み R/G/B × 強度 4/8/12/16（計48試行）",
            "提示: 60 Hz フルスクリーン、正/反転を約2秒（実効～30 Hz 点滅）",
            "手順: 灰色1秒 → 刺激3秒 → 評定（1〜5、時間制限なし）",
            "視聴距離: 約50 cm（読み取り撮影時と同じ目安）",
            "分析: 条件ごと MOS と 95%信頼区間（t分布、n=13）",
        ],
    )

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "評価尺度（ITU-R BT.500 型）")
    scale_lines = [f"{score} … {label}" for score, label in sorted(RATING_LABELS.items(), reverse=True)]
    _add_bullets(s, prs, scale_lines, top=1800000, size=24)

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "全体傾向（4画像プール）")
    _add_figure_caption(s, "強度4〜16（4画像プール・95%CI）。")
    _add_figure(s, figs["pooled_all"])

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "読取実験と同じ強度 4 / 8 / 12")
    _add_figure_caption(s, "10分発表スライドと同じ強度範囲でのプール結果。")
    _add_figure(s, figs["pooled_412"])

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "画像別のばらつき")
    _add_figure_caption(s, "各画像で R/G/B × 強度4〜16（95%CI付き）。")
    _add_figure(s, figs["by_image"], height=5000000)

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "強度12・画像×チャネル")
    _add_figure(s, figs["heat_12"], top=1800000, height=4200000)
    _add_bullets(
        s,
        prs,
        [
            "G は全画像で MOS が低め（ちらつきを感じやすい）",
            "Construction は B も含め相対的に許容が高い",
            "Nature では B は強度12でも MOS≧3.4（G は≈1.4）",
        ],
        top=6100000,
        size=18,
    )

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "強度8・画像×チャネル")
    _add_figure(s, figs["heat_8"], top=1800000, height=4200000)
    _add_bullets(
        s,
        prs,
        [
            "強度8: 多くの条件で MOS≧4 だが、画像・Gで例外あり",
            "読取実験では強度8でも復号は限定的 → 不可視だけでは読取は保証されない",
        ],
        top=6100000,
        size=18,
    )

    b12_png = fig_dir / B12_FIG.name
    export_b12_fig(summary, MID_FAST_ROOT, b12_png)

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "事例：Construction × B × 強度12 — 見えにくいが読める")
    _add_bullets(
        s,
        prs,
        [
            "主観：MOS≈4.8（n=13）→ 尺度上「知覚できるが気にならない」付近",
            "客観：強度12・露光1/125・45–90 Hz で 6条件中5条件が復号成功",
            "知覚（輝度加重・ちらつき融合）と読取（同期検波）は経路が異なるため両立しうる",
            "復号寄与は同期検波中心（差分ペア・時間FFTは本6条件で0）",
        ],
        top=1180000,
        size=17,
    )
    s.shapes.add_picture(
        str(b12_png),
        BODY_L,
        3100000,
        width=BODY_W,
        height=3800000,
    )

    s = _blank_slide(prs, blank_layout)
    _add_title(s, "説明用メモ（所見）")
    _add_bullets(
        s,
        prs,
        [
            "埋め込みチャネル G は、強度を上げるとちらつきが顕著になりやすい（プールで顕著）",
            "画像依存が大きい: 同じ強度12でも Construction のB と Fireworks のG で印象が異なる",
            "10分発表では強度4/8/12と復号（4画像プール）を並置; 本資料は主観の細部",
            "強度16は実験には含むが、読取側の主比較は12まで",
        ],
        top=1500000,
        size=20,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="教授向け主観評価 pptx 生成")
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    build(args.summary.resolve(), args.fig_dir.resolve(), args.out.resolve())
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()