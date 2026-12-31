"""Offline checks for the two Leduc benchmarks and the exact seed comparison."""

import statistics
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pyspiel
from open_spiel.python import policy

from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import (
    _exact_metrics,
    save_policy_table,
    sha256,
)
from experiments.leduc_poker.deep_cfr_selected_vs_paper import analysis, config, run


class SelectedVsPaperTest(unittest.TestCase):
    def test_selected_checkpoints_match_training_milestones(self):
        rows = config.sources()
        self.assertEqual(len(set(r["sha256"] for r in rows)), 10)
        for exp, mean, iterations in (
            (37, .05153484728785527, [12700, 12250, 12250, 11900, 13150]),
            (38, .06830041583357492, [226, 227, 222, 215, 225]),
        ):
            by_seed = {r["seed"]: r for r in rows if r["experiment"] == exp}
            self.assertEqual([by_seed[s]["iteration"] for s in config.SEEDS], iterations)
            self.assertAlmostEqual(statistics.mean(r["exploitability"] for r in by_seed.values()),
                                   mean, places=12)

    def test_joint_seed_resampling_and_orientation(self):
        # Each label has the same effect in both roles, so joint resampling cancels it.
        seeds = config.SEEDS
        policies = {(exp, s): i + int(exp == config.SELECTED)
                    for exp in config.RUNS for i, s in enumerate(seeds)}
        with patch.object(analysis, "exact_seat_averaged_value",
                          side_effect=lambda game, a, b: {"A_EV_seat_averaged": a - b}):
            rows = analysis.play(None, policies, seeds)
        result = analysis.summarise(rows, seeds)
        self.assertEqual((result["pairings"], result["seat_evaluations"]), (25, 50))
        self.assertEqual((result["selected_wins"], result["paper_wins"], result["ties"]),
                         (15, 6, 4))
        self.assertEqual(result["matched_seed_mean"], 1)
        self.assertEqual(result["mean_antes_per_hand"], 1)
        self.assertEqual(result["bootstrap"]["draws"], 3125)
        self.assertEqual(result["bootstrap"]["se"], 0)
        with self.assertRaises(ValueError):
            analysis.summarise(rows[:-1] + [rows[0]], seeds)
        with self.assertRaises(ValueError):
            analysis.summarise([{**rows[0], "A_EV_seat_averaged": float("nan")}] + rows[1:], seeds)
        policies.popitem()
        with self.assertRaises(ValueError):
            analysis.play(None, policies, seeds)

    def test_identical_policy_changes_sign_when_seats_reverse(self):
        game = pyspiel.load_game("leduc_poker")
        p = policy.TabularPolicy(game)
        policies = {key: p for key in product(config.RUNS, [1234])}
        row, = analysis.play(game, policies, [1234])
        self.assertAlmostEqual(row["A_EV_as_player_0"], -row["A_EV_as_player_1"])
        self.assertAlmostEqual(row["A_EV_seat_averaged"], 0)

    def test_verify_table_and_reject_wrong_score_or_bytes(self):
        game = pyspiel.load_game("leduc_poker")
        row = next(r for r in config.sources() if r["experiment"] == config.PAPER)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = run.input_path(root, row)
            table = save_policy_table(game, policy.UniformRandomPolicy(game), path, {
                **row, "active_training_seconds": 3600 * row["training_hours"]})
            score = _exact_metrics(game, table)["exploitability"]
            row.update(size_bytes=path.stat().st_size, sha256=sha256(path), exploitability=score)
            _, check = run.prepare(game, path, row, root)
            self.assertEqual(check["exploitability"], score)
            with self.assertRaisesRegex(ValueError, "Exploitability"):
                run.prepare(game, path, {**row, "exploitability": score + .01}, root)
            with self.assertRaisesRegex(ValueError, "Wrong paper"):
                run.prepare(game, path, {**row, "iteration": row["iteration"] + 1}, root)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run.prepare(game, path, {**row, "sha256": "0" * 64}, root)

    def test_invalid_seed_set_or_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for seeds in [(), (1234, 1234), (1,)]:
                with self.assertRaises(ValueError):
                    run.run(path, path, seeds)
            with self.assertRaisesRegex(FileNotFoundError, "10 policies"):
                run.run(path, path)
