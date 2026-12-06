"""Optional direct oracle against the released MultiOutcomeSampler and PokerRL.

Set STEINBERGER_DEEP_CFR_ROOT and STEINBERGER_POKERRL_ROOT to native checkouts.
This controls both engines' cards, action order, and opponent action draws;
ordinary runs intentionally use different random streams. No native source is
copied here. Source commits are recorded by the solver's fidelity metadata.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from deep_cfr_poker.steinberger_sd_cfr import SteinbergerSDCFRSolver


POKERRL_ROOT = os.environ.get("STEINBERGER_POKERRL_ROOT") or os.environ.get("STEINBERGER_POKERRL_SOURCE")
DEEP_CFR_ROOT = os.environ.get("STEINBERGER_DEEP_CFR_ROOT") or os.environ.get("STEINBERGER_DEEP_CFR_SOURCE")


def _probabilities(legal_actions):
    result = np.zeros(3, dtype=np.float32)
    result[legal_actions] = np.asarray([1., 2., 4.], dtype=np.float32)[legal_actions]
    return result / result.sum()


@unittest.skipUnless(POKERRL_ROOT and DEEP_CFR_ROOT, "Native Deep-CFR and PokerRL checkouts not specified")
class NativeTraversalOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for source in (POKERRL_ROOT, DEEP_CFR_ROOT):
            sys.path.insert(0, str(Path(source)))
        from DeepCFR.workers.la.sampling_algorithms.MultiOutcomeSampler import MultiOutcomeSampler
        from PokerRL.game.games import StandardLeduc
        from PokerRL.game.poker_env_args import LimitPokerEnvArgs
        from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder

        cls.native_builder = FlatLimitPokerEnvBuilder(
            env_cls=StandardLeduc, env_args=LimitPokerEnvArgs(n_seats=2))
        cls.native_records = []

        def record_native(pub_obs, range_idx, legal_action_mask, adv, iteration):
            features = np.concatenate((
                cls.native_builder.lut_holder.LUT_RANGE_IDX_TO_PRIVATE_OBS[range_idx], pub_obs))
            cls.native_records.append((features, adv.cpu().numpy().copy(), iteration))

        cls.native = MultiOutcomeSampler(cls.native_builder,
            [SimpleNamespace(device="cpu", add=record_native) for _ in range(2)],
            avrg_buffers=None, n_actions_traverser_samples=3, after_x_only_one=None)

        class FixedStrategy:
            def get_a_probs(self, pub_obses, range_idxs, legal_actions_lists, to_np):
                result = np.stack([_probabilities(legal) for legal in legal_actions_lists])
                return result if to_np else torch.from_numpy(result)

        cls.strategies = [FixedStrategy(), FixedStrategy()]
        cls.port = SteinbergerSDCFRSolver(config=dict(num_traversals=1,
            advantage_train_steps=1, batch_size=1, memory_capacity=1000), seed=41)
        cls.port_records = []

        def record_port(info_id, targets, iteration):
            cls.port_records.append((cls.port.table.features[info_id].copy(),
                                     np.asarray(targets).copy(), iteration))

        cls.port.advantage_buffers = [SimpleNamespace(add=record_port) for _ in range(2)]
        cls.port._strategy = lambda info_id, player: _probabilities(
            np.flatnonzero(cls.port.table.legal_masks[info_id]))

    def test_all_deals_both_players_and_opponent_action_streams(self):
        wrapper = self.native._env_wrapper
        env = wrapper.env
        cases = 0
        records_checked = 0
        max_target_error = 0.0
        # First/middle/last positive-probability actions exercise folding,
        # calling/checking, raising, and the two-action raise-cap boundary.
        for selected in (0, 1, -1):
            def choose(probabilities):
                legal = np.flatnonzero(np.asarray(probabilities) > 0)
                return int(legal[min(selected, len(legal) - 1)])

            self.port._sample_opponent = choose
            with mock.patch.object(np.random, "shuffle", return_value=None), \
                 mock.patch.object(env, "reshuffle_remaining_deck", return_value=None), \
                 mock.patch.object(torch, "multinomial", side_effect=lambda probs, num_samples: torch.tensor([choose(probs)])):
                for private0, private1, public in itertools.permutations(range(6), 3):
                    wrapper.reset()
                    cards = env.cards_state_dict()
                    card2d = lambda card: [card // 2, card % 2]
                    cards["hand"] = [np.asarray([card2d(card)], dtype=np.int8)
                                     for card in (private0, private1)]
                    remaining = [public] + [card for card in range(6)
                                             if card not in (private0, private1, public)]
                    cards["deck"]["deck_remaining"] = np.asarray(
                        [card2d(card) for card in remaining], dtype=np.int8)
                    env.load_cards_state_dict(cards)
                    native_initial = wrapper.state_dict()
                    port_initial = self.port.game.new_initial_state().child(private0).child(private1)
                    self.port._sample_chance = lambda state: public
                    for traverser in (0, 1):
                        with self.subTest(cards=(private0, private1, public), traverser=traverser, opponent=selected):
                            self.native_records.clear()
                            self.port_records.clear()
                            native_value = self.native._recursive_traversal(
                                start_state_dict=native_initial, traverser=traverser, trav_depth=0,
                                plyrs_range_idxs=[private0, private1],
                                iteration_strats=self.strategies, cfr_iter=6)
                            port_value = self.port._traverse(port_initial, traverser, iteration=7)
                            self.assertAlmostEqual(float(native_value), float(port_value), places=5)
                            self.assertEqual(len(self.native_records), len(self.port_records))
                            for old, new in zip(self.native_records, self.port_records):
                                np.testing.assert_array_equal(new[0], old[0])
                                self.assertEqual(new[2], old[2])
                                # Native uses torch float32 targets and NumPy
                                # scalar returns; the port accumulates NumPy
                                # float32 targets with Python scalar returns.
                                np.testing.assert_allclose(new[1], old[1], atol=2e-6, rtol=2e-6)
                                max_target_error = max(max_target_error,
                                    float(np.max(np.abs(new[1] - old[1]))))
                                records_checked += 1
                            cases += 1
        self.assertEqual(cases, 720)
        self.assertGreater(records_checked, 1000)
        print(f"Native traversal oracle: {cases} cases, {records_checked} replay rows, "
              f"maximum float32 target error {max_target_error:.9g}")


if __name__ == "__main__":
    unittest.main()
