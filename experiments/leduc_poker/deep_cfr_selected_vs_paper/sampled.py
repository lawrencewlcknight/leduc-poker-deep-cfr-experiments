"""Sample seat-swapped Leduc hands using frozen behavioural policies."""

import logging
import math
from itertools import permutations, product

import numpy as np

from .config import PAPER, SELECTED

LOG = logging.getLogger(__name__)
PAIRS_PER_MATCH = 1_000_000
MATCH_SEED = 4037120
BLOCK_SIZE = 5_000


class LeducHands:
    """Cache OpenSpiel transitions, never expected payoffs or hand probabilities."""

    def __init__(self, game):
        if str(game) != "leduc_poker()":
            raise ValueError("This deal sampler requires default six-card Leduc")
        self.deals = list(permutations(range(6), 3))
        self.depth = game.max_game_length()
        children, players, payoffs, keys = [], [], [], []

        def visit(state, public_card):
            if state.is_chance_node():
                # The board only enters the information state at the start of round two.
                state = state.child(public_card)
            node = len(children)
            if state.is_terminal():
                # Absorbing states keep folded hands unchanged as other hands finish.
                children.append([node] * 3)
                players.append(-1)
                keys.append(None)
                payoffs.append(state.returns()[0])
            else:
                children.append([-1] * 3)
                players.append(state.current_player())
                keys.append(state.information_state_string())
                payoffs.append(np.nan)
                for action in state.legal_actions():
                    children[node][action] = visit(state.child(action), public_card)
            return node

        root = game.new_initial_state()
        self.starts = np.array([visit(root.child(i).child(j), board)
                                for i, j, board in self.deals])
        self.children = np.asarray(children)
        self.player = np.asarray(players)
        self.payoff = np.asarray(payoffs)
        self.keys = keys

    def thresholds(self, policy):
        # Use only what the acting player can see, even though the deal is fixed.
        indices = [policy.state_lookup[key] if key is not None else 0 for key in self.keys]
        cdf = np.cumsum(policy.action_probability_array[indices], axis=1)
        cdf /= cdf[:, -1:]
        return cdf[:, :2]

    def play(self, cdf, deals, uniforms):
        """Walk each hand down one sampled path to a terminal state."""
        node = self.starts[deals]
        for u in uniforms:
            actions = np.where(u < cdf[node, 0], 0, np.where(u < cdf[node, 1], 1, 2))
            node = self.children[node, actions]
            if np.any(node < 0):
                raise ValueError("A policy sampled an illegal action")
        values = self.payoff[node]
        if not np.isfinite(values).all():
            raise ValueError("A sampled hand did not finish")
        return values


def draws(match_seed, i, j, block, count, game):
    """Independent streams by matchup and block, shared within a duplicate pair."""
    rng = np.random.Generator(np.random.PCG64([match_seed, i, j, block]))
    return rng.integers(len(game.deals), size=count), rng.random((game.depth, count))


def replay(game, policies, cards, uniforms):
    """Replay a sample through the original OpenSpiel API for audit and cross-checks."""
    state = game.new_initial_state()
    deal, actions, history = iter(cards), iter(uniforms), []
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(next(deal))
            continue
        player = state.current_player()
        probs = policies[player].action_probabilities(state)
        threshold = next(actions) * sum(probs.values())
        for action, probability in sorted(probs.items()):
            threshold -= probability
            if threshold < 0:
                break
        history.append(f"P{player} {state.action_to_string(player, action)}")
        state.apply_action(action)
    return state.returns(), " / ".join(history)


def play(game, policies, seeds, pairs_per_match, match_seed):
    if pairs_per_match < 2 or match_seed < 0:
        raise ValueError("Need at least two deal pairs per matchup and a non-negative seed")
    if set(policies) != set(product((SELECTED, PAPER), seeds)):
        raise ValueError("Expected one policy per method and seed")
    hands = LeducHands(game)
    thresholds = {key: hands.thresholds(p) for key, p in policies.items()}
    rows, blocks, examples = [], [], []
    for i, j in product(seeds, repeat=2):
        a, b = (SELECTED, i), (PAPER, j)
        first = np.where(hands.player[:, None] == 0, thresholds[a], thresholds[b])
        second = np.where(hands.player[:, None] == 0, thresholds[b], thresholds[a])
        net0 = net1 = squares = wins = losses = 0
        for block, start in enumerate(range(0, pairs_per_match, BLOCK_SIZE)):
            count = min(BLOCK_SIZE, pairs_per_match - start)
            deals, u = draws(match_seed, i, j, block, count, hands)
            # Seat 0 keeps its private card. The selected policy changes seats.
            r0 = hands.play(first, deals, u)
            r1 = -hands.play(second, deals, u)
            totals = r0 + r1
            s0, s1 = int(r0.sum()), int(r1.sum())
            ss = int(np.sum(totals ** 2))
            w = int((r0 > 0).sum() + (r1 > 0).sum())
            lost = int((r0 < 0).sum() + (r1 < 0).sum())
            blocks.append(dict(selected_seed=i, paper_seed=j, block=block, pairs=count,
                               selected_net_seat_0=s0, selected_net_seat_1=s1,
                               squared_pair_totals=ss, hands_won=w, hands_lost=lost,
                               hands_tied=2 * count - w - lost))
            net0 += s0
            net1 += s1
            squares += ss
            wins += w
            losses += lost
            if block == 0:
                for k in range(min(2, count)):
                    cards = hands.deals[deals[k]]
                    for seat, order in enumerate(((a, b), (b, a))):
                        pay, history = replay(game, [policies[x] for x in order], cards, u[:, k])
                        if pay[seat] != (r0, r1)[seat][k]:
                            raise ValueError("Sampled payoff disagrees with OpenSpiel replay")
                        examples.append(dict(selected_seed=i, paper_seed=j, pair=k, selected_seat=seat,
                                             deal=cards, actions=history, selected_return=pay[seat]))
        n = pairs_per_match
        mean = (net0 + net1) / (2 * n)
        # Within each pair the hands are dependent. Estimate variance over pair means.
        variance = max(0, squares / 4 - n * mean ** 2) / (n - 1)
        rows.append(dict(selected_seed=i, paper_seed=j, pairs=n, hands=2 * n,
                         hands_won=wins, hands_lost=losses, hands_tied=2 * n - wins - losses,
                         net_antes=net0 + net1, A_EV_as_player_0=net0 / n,
                         A_EV_as_player_1=net1 / n, A_EV_seat_averaged=mean,
                         deal_se=math.sqrt(variance / n)))
        LOG.info("Seeds %s vs %s, %d hands, %+.6f antes/hand", i, j, 2 * n, mean)
    return rows, blocks, examples


def match_totals(rows):
    """Conditional deal uncertainty for the equally weighted, independent matches."""
    return dict(
        **{k: sum(r[k] for r in rows)
           for k in ("pairs", "hands", "hands_won", "hands_lost", "hands_tied", "net_antes")},
        deal_se=math.sqrt(sum(r["deal_se"] ** 2 for r in rows)) / len(rows),
    )
