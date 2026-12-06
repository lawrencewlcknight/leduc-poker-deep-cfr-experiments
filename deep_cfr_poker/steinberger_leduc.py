"""OpenSpiel Leduc observations in Steinberger's PokerRL feature layout.

The author's feedforward Leduc network concatenates five private-card features,
27 simplified heads-up public features, and 32 flat action-history features.
This adapter reconstructs those observations using only information available
to the acting player. It does not import PokerRL or read the opponent's card.

The layout and chip accounting follow PokerRL's ``StandardLeduc``,
``PokerEnv.get_current_obs``, ``FlatHULimitPokerHistoryWrapper``, and private-card
lookup table. In particular, suit slots stay zero and chip features use the
author's 13-chip starting stack, independent of OpenSpiel's 100-chip bookkeeping.
Only default, two-player OpenSpiel ``leduc_poker`` is supported.
"""

# Adapted from PokerRL, Copyright (c) 2019 Eric Steinberger.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


InfoKey = Tuple[int, str]
LEDUC_FEATURE_SIZE = 64
LEDUC_INFORMATION_SETS = 936
AUTHOR_STARTING_STACK = 13


def _validate_game(game) -> None:
    if game.get_type().short_name != "leduc_poker":
        raise ValueError("The author Leduc encoder requires leduc_poker")
    parameters = game.get_parameters()
    if (
        game.num_players() != 2
        or bool(parameters.get("action_mapping", False))
        or bool(parameters.get("suit_isomorphism", False))
    ):
        raise ValueError(
            "The author Leduc encoder requires two players, "
            "action_mapping=false, and suit_isomorphism=false"
        )


def _decision_key(state) -> InfoKey:
    if state.is_chance_node() or state.is_terminal():
        raise ValueError("Leduc features are defined only at player decision nodes")
    player = int(state.current_player())
    return player, str(state.information_state_string(player))


def encode_leduc_state(state) -> np.ndarray:
    """Return the acting player's exact author-style 64-feature observation.

    Indices 0:5 encode the private card; 5:32 contain public table, player and
    board state; 32:64 encode action history. Each round gets 16 history slots:
    eight per player, with check/call then raise for each action taken by that
    player. These are absolute seat indices, as in the original network.
    """
    _validate_game(state.get_game())
    player, _ = _decision_key(state)
    round_index = int(state.round()) - 1
    if round_index not in (0, 1):
        raise ValueError(f"Unexpected Leduc betting round: {round_index + 1}")

    features = np.zeros(LEDUC_FEATURE_SIZE, dtype=np.float32)
    # Both engines use card_id = rank * 2 + suit. The author's suit dimensions
    # remain zero because suits do not affect Leduc hand strength.
    features[int(state.private_card(player)) // 2] = 1.0
    board_card = int(state.public_card())
    if round_index == 1:
        features[27 + board_card // 2] = 1.0

    stacks = [AUTHOR_STARTING_STACK - 1, AUTHOR_STARTING_STACK - 1]
    main_pot = 2
    bets = [0, 0]
    last_action = None
    last_actor = None
    last_total_bet = 0
    sequences = (state.round1(), state.round2())
    for round_number in range(round_index + 1):
        if round_number:
            main_pot += sum(bets)
            bets = [0, 0]
        bet_size = 2 if round_number == 0 else 4
        for turn, action in enumerate(sequences[round_number]):
            action = int(action)
            if action not in (1, 2):
                raise ValueError("A nonterminal Leduc history cannot contain a fold")
            actor = turn % 2
            total_bet = max(bets) + (bet_size if action == 2 else 0)
            stacks[actor] -= total_bet - bets[actor]
            bets[actor] = total_bet
            last_action, last_actor, last_total_bet = action, actor, total_bet
            history_index = 32 + round_number * 16 + actor * 8 + (turn // 2) * 2
            features[history_index + action - 1] = 1.0

    public = features[5:32]
    # PokerRL's public min-raise field uses the generic no-limit calculation,
    # even in fixed-limit Leduc. It is zero with no outstanding bets.
    public[:7] = np.asarray(
        [1, 0, 0, 2 * max(bets) - min(bets), main_pot, max(bets), last_total_bet],
        dtype=np.float64,
    ) / AUTHOR_STARTING_STACK
    if last_action is not None:
        public[7 + last_action] = 1.0
        public[10 + last_actor] = 1.0
    public[12 + player] = 1.0
    public[14 + round_index] = 1.0
    for seat in (0, 1):
        offset = 16 + 3 * seat
        public[offset : offset + 3] = (
            stacks[seat] / AUTHOR_STARTING_STACK,
            bets[seat] / AUTHOR_STARTING_STACK,
            float(stacks[seat] == 0),
        )
    return features


@dataclass(frozen=True)
class LeducInfoTable:
    """Stable information-set indices and precomputed author observations."""

    features: np.ndarray
    legal_masks: np.ndarray
    key_to_index: Dict[InfoKey, int]

    def index(self, state) -> int:
        """Look up a player decision state without exposing hidden information."""
        return self.key_to_index[_decision_key(state)]


def build_leduc_info_table(game=None) -> LeducInfoTable:
    """Enumerate and verify all 936 information sets of default OpenSpiel Leduc.

    Rows are sorted by ``(player, information_state_string)`` for deterministic
    indexing. Repeated states in one information set must produce exactly the
    same features and legal mask; violating that invariant is an error.
    """
    if game is None:
        import pyspiel

        game = pyspiel.load_game("leduc_poker")
    _validate_game(game)
    rows = {}
    stack = [game.new_initial_state()]
    while stack:
        state = stack.pop()
        if state.is_terminal():
            continue
        if state.is_chance_node():
            stack.extend(state.child(action) for action, _ in state.chance_outcomes())
            continue
        key = _decision_key(state)
        features = encode_leduc_state(state)
        mask = np.asarray(state.legal_actions_mask(), dtype=np.float32)
        if key in rows:
            old_features, old_mask = rows[key]
            if not np.array_equal(features, old_features) or not np.array_equal(mask, old_mask):
                raise ValueError(f"Author features or legal actions vary within {key}")
        else:
            rows[key] = features, mask
        stack.extend(state.child(action) for action in state.legal_actions())
    if len(rows) != LEDUC_INFORMATION_SETS:
        raise ValueError(f"Expected 936 Leduc information sets, found {len(rows)}")
    keys = sorted(rows)
    return LeducInfoTable(
        features=np.stack([rows[key][0] for key in keys]),
        legal_masks=np.stack([rows[key][1] for key in keys]),
        key_to_index={key: index for index, key in enumerate(keys)},
    )


__all__ = [
    "AUTHOR_STARTING_STACK",
    "LEDUC_FEATURE_SIZE",
    "LEDUC_INFORMATION_SETS",
    "LeducInfoTable",
    "build_leduc_info_table",
    "encode_leduc_state",
]
