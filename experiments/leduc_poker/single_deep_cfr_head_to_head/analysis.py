"""Exact two-seat Leduc payoffs. Each configuration contributes five trained policies."""

from itertools import combinations, product

import numpy as np

from deep_cfr_poker.evaluation import exact_seat_averaged_value
from .config import METHODS, SEEDS


def play(game, policies):
    """Play all 25 seed combinations for each unordered configuration pair."""
    if set(policies) != set(product(METHODS, SEEDS)):
        raise ValueError("Incomplete or unexpected policy set")
    rows = []
    for a, b in combinations(METHODS, 2):
        for i, j in product(SEEDS, repeat=2):
            ev = exact_seat_averaged_value(game, policies[a, i], policies[b, j])
            rows.append(dict(experiment_a=a, experiment_b=b, seed_a=i, seed_b=j, **ev))
    return rows


def summarise(rows):
    """Resample the five seed labels jointly, preserving reuse of policies across matchups."""
    n = len(SEEDS)
    # Every possible ordered five-draw bootstrap sample, including repeated labels.
    draws = np.array(list(product(range(n), repeat=n)))
    results, scores = [], {exp: [] for exp in METHODS}
    by_pair = {(r["experiment_a"], r["experiment_b"], r["seed_a"], r["seed_b"]):
               r["A_EV_seat_averaged"] for r in rows}
    if len(by_pair) != len(rows) or len(rows) != 3 * n * n:
        raise ValueError("Missing or duplicate matchup")
    for a, b in combinations(METHODS, 2):
        matrix = np.array([[by_pair[a, b, i, j] for j in SEEDS] for i in SEEDS])
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite payoff")
        # A row and a column each represent one policy, not 25 independent observations.
        boot = matrix[draws[:, :, None], draws[:, None, :]].mean(axis=(1, 2))
        mean = float(matrix.mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        results.append(dict(experiment_a=a, experiment_b=b, pairings=n*n,
                            a_mean_antes_per_hand=mean, ci95_low=float(lo), ci95_high=float(hi),
                            a_wins=int((matrix > 0).sum()), ties=int((matrix == 0).sum()),
                            b_wins=int((matrix < 0).sum()), matched_seed_mean=float(matrix.trace()/n)))
        scores[a].append((mean, boot))
        scores[b].append((-mean, -boot))
    standings = []
    for exp, opponents in scores.items():
        lo, hi = np.percentile(np.mean([x[1] for x in opponents], axis=0), [2.5, 97.5])
        standings.append(dict(experiment=exp, configuration=METHODS[exp],
                              mean_antes_per_hand=float(np.mean([x[0] for x in opponents])),
                              ci95_low=float(lo), ci95_high=float(hi)))
    return results, sorted(standings, key=lambda row: -row["mean_antes_per_hand"])
