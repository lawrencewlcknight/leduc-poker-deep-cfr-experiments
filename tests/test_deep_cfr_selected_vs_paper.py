"""Offline checks for exact and sampled comparisons of the two Leduc benchmarks."""

import statistics
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyspiel
from open_spiel.python import policy

from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import (
    _exact_metrics,
    save_policy_table,
    sha256,
)
from experiments.leduc_poker.deep_cfr_selected_vs_paper import analysis, config, run, sampled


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


class DuplicateHandsTest(unittest.TestCase):
    def setUp(self):
        self.game = pyspiel.load_game("leduc_poker")
        self.a = policy.TabularPolicy(self.game)
        self.b = policy.TabularPolicy(self.game)
        # A distinct stochastic opponent with nonuniform legal-action probabilities.
        weights = self.b.action_probability_array
        weights *= np.random.default_rng(725).uniform(.1, 1, weights.shape)
        weights /= weights.sum(axis=1, keepdims=True)
        self.policies = {(config.SELECTED, 1234): self.a, (config.PAPER, 1234): self.b}

    def test_all_deals_against_open_spiel_in_both_seats(self):
        hands = sampled.LeducHands(self.game)
        self.assertEqual(len(set(hands.deals)), 120)
        self.assertTrue(all(len(set(cards)) == 3 for cards in hands.deals))
        uniform = np.random.default_rng(409).random((hands.depth, 120))
        for first, second in ((self.a, self.b), (self.b, self.a)):
            table = np.where(hands.player[:, None] == 0,
                             hands.thresholds(first), hands.thresholds(second))
            batch = hands.play(table, np.arange(120), uniform)
            direct = [sampled.replay(self.game, [first, second], cards, uniform[:, k])[0][0]
                      for k, cards in enumerate(hands.deals)]
            np.testing.assert_array_equal(batch, direct)

    def test_self_play_cancels_and_partial_block_counts(self):
        self.policies[config.PAPER, 1234] = self.a
        n = sampled.BLOCK_SIZE + 7
        rows, blocks, _ = sampled.play(self.game, self.policies, [1234], n, 100)
        self.assertEqual([b["pairs"] for b in blocks], [sampled.BLOCK_SIZE, 7])
        totals = sampled.match_totals(rows)
        self.assertEqual(totals["hands"], 2 * n)
        self.assertEqual(totals["hands_won"], totals["hands_lost"])
        self.assertEqual(totals["net_antes"], 0)
        self.assertEqual(totals["deal_se"], 0)

    def test_count_and_standard_error_against_individual_hands(self):
        n = 500
        rows, _, _ = sampled.play(self.game, self.policies, [1234], n, 812)
        hands = sampled.LeducHands(self.game)
        deals, u = sampled.draws(812, 1234, 1234, 0, n, hands)
        payoffs = []
        for k, deal in enumerate(deals):
            pair = [sampled.replay(self.game, order, hands.deals[deal], u[:, k])[0][seat]
                    for seat, order in enumerate(((self.a, self.b), (self.b, self.a)))]
            payoffs.append(pair)
        pairs = np.array(payoffs)
        self.assertEqual(rows[0]["hands_won"], int((pairs > 0).sum()))
        self.assertEqual(rows[0]["hands_lost"], int((pairs < 0).sum()))
        self.assertEqual(rows[0]["hands_tied"], int((pairs == 0).sum()))
        self.assertAlmostEqual(rows[0]["A_EV_seat_averaged"], pairs.mean())
        self.assertAlmostEqual(rows[0]["deal_se"], pairs.mean(axis=1).std(ddof=1) / np.sqrt(n))
        with self.assertRaises(ValueError):
            sampled.play(self.game, self.policies, [1234], 0, 812)
