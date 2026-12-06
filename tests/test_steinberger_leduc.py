"""Leduc feature checks, including an optional exhaustive native PokerRL oracle.

Run with ``python -m unittest discover -s tests -p test_steinberger_leduc.py``.
Set ``STEINBERGER_POKERRL_ROOT`` to the author's PokerRL checkout to also check
all 120 ordered deals against the native environment and feature extractor.
PokerRL is a test oracle only, never a production dependency of the adapter.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pyspiel

from deep_cfr_poker.steinberger_leduc import (
    build_leduc_info_table,
    encode_leduc_state,
)


class LeducEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = pyspiel.load_game("leduc_poker")
        cls.table = build_leduc_info_table(cls.game)

    def state(self, *history):
        state = self.game.new_initial_state()
        for action in history:
            state = state.child(action)
        return state

    def test_initial_layout_and_private_suit_invariance(self):
        expected = np.zeros(64, dtype=np.float32)
        expected[0] = 1.0  # private rank zero; both suit slots remain zero
        expected[5] = 1 / 13
        expected[9] = 2 / 13  # main pot contains the antes
        expected[17] = 1.0  # seat zero acts
        expected[19] = 1.0  # preflop
        expected[21] = expected[24] = 12 / 13
        np.testing.assert_array_equal(encode_leduc_state(self.state(0, 3)), expected)
        np.testing.assert_array_equal(encode_leduc_state(self.state(1, 3)), expected)

    def test_last_action_survives_round_transition_and_bets_reset(self):
        # Seat zero checks, seat one raises, seat zero calls; then public card.
        features = encode_leduc_state(self.state(0, 3, 1, 2, 1, 4))
        self.assertEqual(features[8], 0.0)  # author's min raise, not the big bet
        self.assertEqual(features[9], np.float32(6 / 13))
        self.assertEqual(features[10], 0.0)  # no outstanding bet on the flop
        self.assertEqual(features[11], np.float32(2 / 13))  # last call's total
        self.assertEqual(features[13], 1.0)  # last action: check/call
        self.assertEqual(features[15], 1.0)  # last actor: seat zero
        self.assertEqual(features[20], 1.0)  # flop
        self.assertEqual(features[29], 1.0)  # public rank two
        np.testing.assert_array_equal(np.flatnonzero(features[32:]), [0, 2, 9])

    def test_allin_flag_and_round_specific_history(self):
        features = encode_leduc_state(self.state(0, 3, 2, 2, 1, 4, 2, 2))
        self.assertEqual(features[24], 0.0)  # seat one's remaining stack
        self.assertEqual(features[25], np.float32(8 / 13))
        self.assertEqual(features[26], 1.0)  # seat one is all in
        self.assertEqual(features[8], np.float32(12 / 13))
        np.testing.assert_array_equal(np.flatnonzero(features[32:]), [1, 2, 9, 17, 25])

    def test_rejects_other_games_variants_and_nondecision_nodes(self):
        for specification in (
            "kuhn_poker", "leduc_poker(players=3)",
            "leduc_poker(action_mapping=true)", "leduc_poker(suit_isomorphism=true)",
        ):
            with self.subTest(game=specification), self.assertRaises(ValueError):
                build_leduc_info_table(pyspiel.load_game(specification))
        for state in (self.game.new_initial_state(), self.state(0, 3, 2, 0)):
            with self.assertRaises(ValueError):
                encode_leduc_state(state)
            with self.assertRaises(ValueError):
                self.table.index(state)

    def test_complete_table_is_information_set_consistent(self):
        self.assertEqual(self.table.features.shape, (936, 64))
        self.assertEqual(self.table.legal_masks.shape, (936, 3))
        self.assertEqual(self.table.features.dtype, np.float32)
        self.assertEqual(self.table.legal_masks.dtype, np.float32)
        self.assertEqual(list(self.table.key_to_index), sorted(self.table.key_to_index))
        visits = 0
        seen = set()
        stack = [self.game.new_initial_state()]
        while stack:
            state = stack.pop()
            if state.is_terminal():
                continue
            if state.is_chance_node():
                stack.extend(state.child(action) for action, _ in state.chance_outcomes())
                continue
            index = self.table.index(state)
            seen.add(index)
            visits += 1
            np.testing.assert_array_equal(self.table.features[index], encode_leduc_state(state))
            np.testing.assert_array_equal(self.table.legal_masks[index], state.legal_actions_mask())
            stack.extend(state.child(action) for action in state.legal_actions())
        self.assertEqual(visits, 3780)
        self.assertEqual(len(seen), 936)

    @unittest.skipUnless(os.environ.get("STEINBERGER_POKERRL_ROOT"), "Native PokerRL oracle not configured")
    def test_exhaustive_native_pokerrl_feature_and_game_parity(self):
        root = Path(os.environ["STEINBERGER_POKERRL_ROOT"]).resolve()
        self.assertTrue((root / "PokerRL").is_dir(), str(root))
        sys.path.insert(0, str(root))
        try:
            from PokerRL.game.games import StandardLeduc
            from PokerRL.game.poker_env_args import LimitPokerEnvArgs
            from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder
        finally:
            sys.path.pop(0)
        builder = FlatLimitPokerEnvBuilder(
            env_cls=StandardLeduc, env_args=LimitPokerEnvArgs(n_seats=2)
        )
        wrapper = builder.get_new_wrapper(is_evaluating=True)
        native = wrapper.env
        self.assertEqual(builder.complete_obs_size, 64)
        counts = {"decisions": 0, "terminals": 0}
        seen_indices = set()

        def walk(state, public_card, done=False, reward=None):
            if state.is_chance_node():
                self.assertIn(public_card, dict(state.chance_outcomes()))
                state = state.child(public_card)
            self.assertEqual(state.is_terminal(), done, state.history())
            if done:
                counts["terminals"] += 1
                np.testing.assert_allclose(
                    state.returns(), np.asarray(reward) * native.REWARD_SCALAR,
                    atol=0.0, rtol=0.0,
                )
                return
            counts["decisions"] += 1
            self.assertEqual(state.current_player(), native.current_player.seat_id)
            self.assertEqual(state.legal_actions(), native.get_legal_actions())
            rank, suit = native.seats[state.current_player()].hand[0]
            private = builder.lut_holder.LUT_RANGE_IDX_TO_PRIVATE_OBS[int(rank) * 2 + int(suit)]
            expected = np.concatenate((private, wrapper.get_current_obs()))
            index = self.table.index(state)
            seen_indices.add(index)
            np.testing.assert_array_equal(self.table.features[index], expected, err_msg=str(state.history()))
            saved = wrapper.state_dict()
            for action in state.legal_actions():
                wrapper.load_state_dict(saved)
                _, next_reward, next_done, _ = wrapper.step(action)
                walk(state.child(action), public_card, next_done, next_reward)
            wrapper.load_state_dict(saved)

        for card_zero, card_one, public_card in itertools.permutations(range(6), 3):
            wrapper.reset()
            cards = native.cards_state_dict()
            cards["hand"] = [
                np.asarray([[card // 2, card % 2]], dtype=np.int8)
                for card in (card_zero, card_one)
            ]
            remaining = [public_card] + [
                card for card in range(6) if card not in (card_zero, card_one, public_card)
            ]
            cards["deck"]["deck_remaining"] = np.asarray(
                [[card // 2, card % 2] for card in remaining], dtype=np.int8
            )
            native.load_cards_state_dict(cards)
            walk(self.state(card_zero, card_one), public_card)
        self.assertEqual(counts, {"decisions": 4320, "terminals": 5880})
        self.assertEqual(len(seen_indices), 936)


if __name__ == "__main__":
    unittest.main()
