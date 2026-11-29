#!/usr/bin/env python3
"""本実験の評定を条件ごとに集計し、MOS と 95% 信頼区間を出す。

完了セッション（session.json の completed が真、かつ aborted でない）だけを使う。
練習試行と aborted=1 の行は除く。中断セッションは一覧に出して平均に入れない。

  python R8/subjective_eval/aggregate.py
  python R8/subjective_eval/aggregate.py --results-dir R8/subjective_eval/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from scipy.stats import t as student_t
except ImportError:  # pragma: no cover - analysis env has scipy
    student_t = None

from R8.subjective_eval.experiment import (
    CHANNELS,
    IMAGES,
    INTENSITIES,
    RESULTS_ROOT,
)

_Z_FALLBACK = 1.96
_warned_z = False


@dataclass(frozen=True)
class CiResult:
    n: int
    mos: float | None
    low: float | None
    high: float | None
    method: str


@dataclass(frozen=True)
class Collected:
    rows: list[dict]
    excluded: list[str]
    warnings: list[str]


def critical_value(df: int) -> tuple[float, str]:
    """Two-sided 95% critical value. Student's t, or 1.96 if scipy is missing."""
    global _warned_z
    if student_t is not None and df >= 1:
        return float(student_t.ppf(0.975, df)), "t"
    if not _warned_z:
        print(
            "[WARN] scipy が無いため 95% CI は正規近似 1.96 を使います。",
            file=sys.stderr,
        )
        _warned_z = True
    return _Z_FALLBACK, "z"


def mean_ci(
    values: list[float],
    critical_fn=None,
) -> CiResult:
    if critical_fn is None:
        critical_fn = critical_value
    n = len(values)
    if n == 0:
        return CiResult(0, None, None, None, "empty")
    mos = float(statistics.fmean(values))
    if n == 1:
        return CiResult(1, mos, None, None, "undefined")
    deviation = float(statistics.stdev(values))
    crit, method = critical_fn(n - 1)
    half = float(crit) * deviation / math.sqrt(n)
    return CiResult(n, mos, mos - half, mos + half, method)


def session_is_complete(data: dict) -> bool:
    return bool(data.get("completed")) and not bool(data.get("aborted"))


def iter_session_dirs(results_root: Path) -> list[Path]:
    found: list[Path] = []
    if not results_root.exists():
        return found
    for participant in sorted(results_root.iterdir(), key=lambda p: p.name):
        if not participant.is_dir():
            continue
        if re.fullmatch(r"P\d+", participant.name, flags=re.IGNORECASE) is None:
            continue
        for stamp in sorted(participant.iterdir(), key=lambda p: p.name):
            if stamp.is_dir():
                found.append(stamp)
    return found


def _rating_value(raw: str) -> int | None:
    text = str(raw).strip()
    if text == "":
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    if value not in (1, 2, 3, 4, 5):
        return None
    return value


def load_sessions(results_root: Path) -> Collected:
    rows: list[dict] = []
    excluded: list[str] = []
    warnings: list[str] = []
    for session_dir in iter_session_dirs(results_root):
        label = f"{session_dir.parent.name}/{session_dir.name}"
        session_path = session_dir / "session.json"
        ratings_path = session_dir / "ratings.csv"
        if not session_path.exists():
            excluded.append(f"{label} session.json がありません")
            continue
        try:
            payload = json.loads(session_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            excluded.append(f"{label} session.json を読めません ({exc})")
            continue
        if not session_is_complete(payload):
            reason = "中断" if payload.get("aborted") else "未完了"
            excluded.append(f"{label} {reason}")
            continue
        if not ratings_path.exists():
            excluded.append(f"{label} 完了だが ratings.csv がありません")
            continue
        with ratings_path.open(encoding="utf-8", newline="") as handle:
            for line_no, record in enumerate(csv.DictReader(handle), start=2):
                if str(record.get("is_practice", "")).strip() in {"1", "true", "True"}:
                    continue
                if str(record.get("aborted", "")).strip() in {"1", "true", "True"}:
                    continue
                rating = _rating_value(record.get("rating", ""))
                if rating is None:
                    warnings.append(f"{label} 行{line_no} の評定をスキップしました")
                    continue
                image = str(record.get("image", "")).strip()
                channel = str(record.get("channel", "")).strip()
                try:
                    intensity = int(str(record.get("intensity", "")).strip())
                except ValueError:
                    warnings.append(f"{label} 行{line_no} の強度をスキップしました")
                    continue
                if image not in IMAGES or channel not in CHANNELS or intensity not in INTENSITIES:
                    warnings.append(f"{label} 行{line_no} は本実験の条件にありません")
                    continue
                rows.append(
                    {
                        "participant_id": str(record.get("participant_id", "")).strip(),
                        "image": image,
                        "channel": channel,
                        "intensity": intensity,
                        "rating": rating,
                    }
                )
    return Collected(rows=rows, excluded=excluded, warnings=warnings)


def _cell(grouping: str, image: str, channel: str, intensity: int, values: list[float]) -> dict:
    ci = mean_ci(values)
    return {
        "grouping": grouping,
        "image": image,
        "channel": channel,
        "intensity": intensity,
        "n": ci.n,
        "mos": ci.mos,
        "ci95_low": ci.low,
        "ci95_high": ci.high,
        "ci_method": ci.method if ci.n >= 2 else "",
    }


def summarize(rows: list[dict]) -> list[dict]:
    by_full: dict[tuple[str, str, int], list[float]] = {
        (image, channel, intensity): []
        for image in IMAGES
        for channel in CHANNELS
        for intensity in INTENSITIES
    }
    by_channel: dict[tuple[str, int], list[float]] = {
        (channel, intensity): [] for channel in CHANNELS for intensity in INTENSITIES
    }
    for row in rows:
        key_full = (row["image"], row["channel"], int(row["intensity"]))
        key_channel = (row["channel"], int(row["intensity"]))
        by_full[key_full].append(float(row["rating"]))
        by_channel[key_channel].append(float(row["rating"]))
    table: list[dict] = []
    for image in IMAGES:
        for channel in CHANNELS:
            for intensity in INTENSITIES:
                table.append(
                    _cell(
                        "image_channel_intensity",
                        image,
                        channel,
                        intensity,
                        by_full[(image, channel, intensity)],
                    )
                )
    for channel in CHANNELS:
        for intensity in INTENSITIES:
            table.append(
                _cell(
                    "channel_intensity",
                    "",
                    channel,
                    intensity,
                    by_channel[(channel, intensity)],
                )
            )
    return table


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def write_summary(path: Path, table: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "grouping",
        "image",
        "channel",
        "intensity",
        "n",
        "mos",
        "ci95_low",
        "ci95_high",
        "ci_method",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in table:
            writer.writerow(
                {
                    "grouping": row["grouping"],
                    "image": row["image"],
                    "channel": row["channel"],
                    "intensity": row["intensity"],
                    "n": row["n"],
                    "mos": _fmt(row["mos"]),
                    "ci95_low": _fmt(row["ci95_low"]),
                    "ci95_high": _fmt(row["ci95_high"]),
                    "ci_method": row["ci_method"],
                }
            )


def format_report(collected: Collected, table: list[dict], out_path: Path) -> str:
    lines: list[str] = []
    if collected.excluded:
        lines.append("集計から除外したセッション:")
        lines.extend(f"  {item}" for item in collected.excluded)
    else:
        lines.append("除外セッション: なし")
    if collected.warnings:
        lines.append("警告:")
        lines.extend(f"  {item}" for item in collected.warnings)
    lines.append("")
    lines.append("画像 × 色 × 強度")
    lines.append("image\tchannel\tintensity\tn\tMOS\t95%CI")
    for row in table:
        if row["grouping"] != "image_channel_intensity":
            continue
        lines.append(
            f"{row['image']}\t{row['channel']}\t{row['intensity']}\t{row['n']}\t"
            f"{_fmt(row['mos'])}\t{_fmt(row['ci95_low'])}..{_fmt(row['ci95_high'])}"
        )
    lines.append("")
    lines.append("色 × 強度（画像をプール）")
    lines.append("channel\tintensity\tn\tMOS\t95%CI")
    for row in table:
        if row["grouping"] != "channel_intensity":
            continue
        lines.append(
            f"{row['channel']}\t{row['intensity']}\t{row['n']}\t"
            f"{_fmt(row['mos'])}\t{_fmt(row['ci95_low'])}..{_fmt(row['ci95_high'])}"
        )
    lines.append("")
    lines.append(f"保存: {out_path}")
    return "\n".join(lines) + "\n"


def aggregate(results_root: Path, out_path: Path) -> str:
    collected = load_sessions(results_root)
    table = summarize(collected.rows)
    write_summary(out_path, table)
    return format_report(collected, table, out_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本実験の MOS と 95% CI を集計する")
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_ROOT))
    parser.add_argument("--out", type=str, default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results_root = Path(args.results_dir)
    if not results_root.is_absolute():
        results_root = (Path.cwd() / results_root).resolve()
    out_path = Path(args.out) if args.out else results_root / "mos_summary.csv"
    if not out_path.is_absolute():
        out_path = (Path.cwd() / out_path).resolve()
    if not results_root.exists():
        print(f"[INFO] 結果ディレクトリがまだありません: {results_root}")
    report = aggregate(results_root, out_path)
    sys.stdout.write(report)


if __name__ == "__main__":
    main(sys.argv[1:])
