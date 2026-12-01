"""Protocol tests for the formal flicker rating experiment. No display required."""

from __future__ import annotations

import csv
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

from R8.subjective_eval.aggregate import (
    critical_value,
    load_sessions,
    mean_ci,
    session_is_complete,
    summarize,
    write_summary,
)
from R8.subjective_eval.experiment import (
    BREAK_AFTER,
    CHANNELS,
    CSV_FIELDS,
    IMAGES,
    INTENSITIES,
    ISI_GRAY,
    ISI_SEC,
    N_MAIN,
    RATING_LABELS,
    STIM_SEC,
    Trial,
    append_rating,
    build_main_trials,
    build_session_payload,
    flicker_hold,
    make_hud,
    next_participant_id,
    practice_trial,
    rating_lines,
    session_steps,
)


class ProtocolTests(unittest.TestCase):
    def test_factorial_is_48(self) -> None:
        self.assertEqual(len(IMAGES), 4)
        self.assertEqual(CHANNELS, ["R", "G", "B"])
        self.assertEqual(INTENSITIES, [4, 8, 12, 16])
        self.assertEqual(N_MAIN, 48)
        self.assertEqual(BREAK_AFTER, 24)
        self.assertEqual(ISI_SEC, 1.0)
        self.assertEqual(STIM_SEC, 3.0)
        self.assertEqual(ISI_GRAY, (128, 128, 128))

    def test_scale_is_five_point_impairment(self) -> None:
        self.assertEqual(set(RATING_LABELS), {1, 2, 3, 4, 5})
        self.assertEqual(RATING_LABELS[5], "知覚できない")
        self.assertEqual(RATING_LABELS[1], "非常に気になる")
        self.assertNotIn("全く分からない", " ".join(RATING_LABELS.values()))

    def test_csv_has_no_name(self) -> None:
        self.assertNotIn("participant_name", CSV_FIELDS)
        self.assertNotIn("name", CSV_FIELDS)
        self.assertEqual(
            CSV_FIELDS,
            [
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
            ],
        )

    def test_session_payload_has_no_name(self) -> None:
        trials = build_main_trials(1)
        payload = build_session_payload("P01", 1, trials, 60.0)
        blob = json.dumps(payload)
        self.assertNotIn("participant_name", payload)
        self.assertNotIn("name", payload)
        self.assertNotIn("氏名", blob)
        self.assertEqual(payload["n_main"], 48)
        self.assertEqual(payload["break_after"], 24)
        self.assertEqual(len(payload["trial_order"]), 48)

    def test_next_participant_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(next_participant_id(root), "P01")
            (root / "P01").mkdir()
            (root / "P02").mkdir()
            (root / "notes").mkdir()
            (root / "mos_summary.csv").write_text("x", encoding="utf-8")
            self.assertEqual(next_participant_id(root), "P03")
            (root / "P09").mkdir()
            self.assertEqual(next_participant_id(root), "P10")

    def test_shuffle_covers_each_condition_once(self) -> None:
        first = build_main_trials(7)
        second = build_main_trials(7)
        other = build_main_trials(8)
        self.assertEqual([trial.trial_index for trial in first], list(range(1, 49)))
        keys = {(trial.image, trial.channel, trial.intensity) for trial in first}
        self.assertEqual(len(keys), 48)
        self.assertEqual(
            [(t.image, t.channel, t.intensity) for t in first],
            [(t.image, t.channel, t.intensity) for t in second],
        )
        self.assertNotEqual(
            [(t.image, t.channel, t.intensity) for t in first],
            [(t.image, t.channel, t.intensity) for t in other],
        )
        self.assertTrue(all(not trial.is_practice for trial in first))

    def test_practice_is_outside_the_48(self) -> None:
        practice = practice_trial()
        self.assertEqual(practice.trial_index, 0)
        self.assertTrue(practice.is_practice)
        self.assertEqual((practice.image, practice.channel, practice.intensity), ("rice", "G", 8))

    def test_break_is_once_after_trial_24(self) -> None:
        steps = session_steps()
        self.assertEqual(steps[0], "start")
        self.assertEqual(steps[1], "practice")
        self.assertEqual(steps[2], "ready")
        self.assertEqual(steps.count("break"), 1)
        break_at = steps.index("break")
        self.assertEqual(steps[break_at - 1], "trial:24")
        self.assertEqual(steps[break_at + 1], "trial:25")
        self.assertEqual(steps[-2], "trial:48")
        self.assertEqual(steps[-1], "end")
        self.assertLess(steps.index("practice"), steps.index("trial:1"))
        with self.assertRaises(ValueError):
            session_steps(n_main=48, break_after=48)

    def test_flicker_hold_targets_30hz(self) -> None:
        self.assertEqual(flicker_hold(60), (1, 30.0))
        self.assertEqual(flicker_hold(180), (3, 30.0))
        self.assertEqual(flicker_hold(120), (2, 30.0))
        hold, hz = flicker_hold(60)
        self.assertEqual(hold, 1)
        self.assertAlmostEqual(hz, 30.0)

    def test_append_rating_flushes_without_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ratings.csv"
            append_rating(
                path,
                {
                    "participant_id": "P01",
                    "trial_index": 0,
                    "is_practice": 1,
                    "image": "rice",
                    "channel": "G",
                    "intensity": 8,
                    "rating": "",
                    "rt_ms": "",
                    "t_isi": "t0",
                    "t_stim": "",
                    "t_response": "",
                    "aborted": 1,
                    "participant_name": "should-drop",
                },
            )
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("participant_name", text)
            self.assertNotIn("should-drop", text)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["aborted"], "1")
            self.assertEqual(rows[0]["rating"], "")
            self.assertEqual(rows[0]["participant_id"], "P01")
            append_rating(
                path,
                {
                    "participant_id": "P01",
                    "trial_index": 1,
                    "is_practice": 0,
                    "image": "ex",
                    "channel": "R",
                    "intensity": 4,
                    "rating": 5,
                    "rt_ms": 800,
                    "t_isi": "t1",
                    "t_stim": "t2",
                    "t_response": "t3",
                    "aborted": 0,
                },
            )
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count("participant_id"), 1)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["rating"], "5")
            self.assertEqual(rows[1]["aborted"], "0")

    def test_hud_draws_id_without_condition_slot(self) -> None:
        body = ["説明", "", *rating_lines(), "視聴距離は約50cmです。"]
        for width, height in ((1920, 1080), (1280, 720)):
            image = make_hud(
                width,
                height,
                progress="12/48",
                show_abort=True,
                title="ちらつき評定",
                id_text="P01",
                body_lines=body,
                footer="Enter で開始",
            )
            self.assertEqual(image.shape, (height, width, 4))
            self.assertGreater(int(image[:, :, 3].max()), 0)


class AggregateTests(unittest.TestCase):
    def test_critical_value_matches_student_t_or_z(self) -> None:
        crit, method = critical_value(4)
        if method == "t":
            self.assertAlmostEqual(crit, 2.776445105, places=5)
        else:
            self.assertEqual(method, "z")
            self.assertEqual(crit, 1.96)

    def test_mean_ci_known_interval(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = mean_ci(values, critical_fn=lambda df: (2.0, "t"))
        deviation = statistics.stdev(values)
        half = 2.0 * deviation / math.sqrt(5)
        self.assertEqual(result.n, 5)
        self.assertAlmostEqual(result.mos or 0.0, 3.0)
        self.assertAlmostEqual(result.low or 0.0, 3.0 - half)
        self.assertAlmostEqual(result.high or 0.0, 3.0 + half)
        self.assertEqual(result.method, "t")

    def test_mean_ci_n1_and_empty(self) -> None:
        single = mean_ci([4.0])
        self.assertEqual(single.n, 1)
        self.assertEqual(single.mos, 4.0)
        self.assertIsNone(single.low)
        self.assertIsNone(single.high)
        self.assertEqual(single.method, "undefined")
        empty = mean_ci([])
        self.assertEqual(empty.n, 0)
        self.assertIsNone(empty.mos)
        self.assertEqual(empty.method, "empty")

    def test_incomplete_and_practice_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_session(
                root / "P01" / "run_ok",
                completed=True,
                aborted=False,
                rows=[
                    self._row(0, 1, "rice", "G", 8, "", 0),
                    self._row(1, 0, "rice", "R", 4, "5", 0),
                    self._row(2, 0, "rice", "R", 4, "", 1),
                    self._row(3, 0, "ex", "B", 16, "2", 0),
                ],
            )
            self._write_session(
                root / "P02" / "run_abort",
                completed=False,
                aborted=True,
                rows=[self._row(1, 0, "hocho", "G", 12, "1", 0)],
            )
            self._write_session(
                root / "Photos" / "run",
                completed=True,
                aborted=False,
                rows=[self._row(1, 0, "ex", "R", 4, "1", 0)],
            )
            collected = load_sessions(root)
            self.assertEqual(len(collected.rows), 2)
            self.assertEqual(
                {(row["image"], row["rating"]) for row in collected.rows},
                {("rice", 5), ("ex", 2)},
            )
            self.assertTrue(any("P02" in item for item in collected.excluded))
            self.assertFalse(any("Photos" in item for item in collected.excluded))
            table = summarize(collected.rows)
            full = [row for row in table if row["grouping"] == "image_channel_intensity"]
            pooled = [row for row in table if row["grouping"] == "channel_intensity"]
            self.assertEqual(len(full), 48)
            self.assertEqual(len(pooled), 12)
            rice = next(row for row in full if row["image"] == "rice" and row["channel"] == "R" and row["intensity"] == 4)
            self.assertEqual(rice["n"], 1)
            self.assertEqual(rice["mos"], 5.0)
            self.assertIsNone(rice["ci95_low"])
            empty_cell = next(
                row for row in full if row["image"] == "hocho" and row["channel"] == "G" and row["intensity"] == 12
            )
            self.assertEqual(empty_cell["n"], 0)
            self.assertIsNone(empty_cell["mos"])
            out = root / "mos_summary.csv"
            write_summary(out, table)
            text = out.read_text(encoding="utf-8")
            self.assertIn("image_channel_intensity", text)
            self.assertIn("channel_intensity", text)
            self.assertNotIn("participant_name", text)

    def test_empty_results_still_emit_the_grid(self) -> None:
        collected_rows: list[dict] = []
        table = summarize(collected_rows)
        self.assertEqual(len(table), 60)
        self.assertTrue(all(row["n"] == 0 for row in table))
        self.assertTrue(session_is_complete({"completed": True, "aborted": False}))
        self.assertFalse(session_is_complete({"completed": True, "aborted": True}))
        self.assertFalse(session_is_complete({"completed": False, "aborted": False}))

    def _row(
        self,
        trial_index: int,
        is_practice: int,
        image: str,
        channel: str,
        intensity: int,
        rating: str,
        aborted: int,
    ) -> dict:
        return {
            "participant_id": "P01",
            "trial_index": trial_index,
            "is_practice": is_practice,
            "image": image,
            "channel": channel,
            "intensity": intensity,
            "rating": rating,
            "rt_ms": "",
            "t_isi": "",
            "t_stim": "",
            "t_response": "",
            "aborted": aborted,
        }

    def _write_session(self, directory: Path, *, completed: bool, aborted: bool, rows: list[dict]) -> None:
        directory.mkdir(parents=True)
        payload = {"participant_id": directory.parent.name, "completed": completed, "aborted": aborted}
        (directory / "session.json").write_text(json.dumps(payload), encoding="utf-8")
        with (directory / "ratings.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)


class TrialIdentityTests(unittest.TestCase):
    def test_asset_names(self) -> None:
        trial = Trial(1, False, "ex", "R", 16)
        self.assertEqual(trial.normal_name, "ex_16_normalR.png")
        self.assertEqual(trial.inv_name, "ex_16_invR.png")


if __name__ == "__main__":
    unittest.main()
