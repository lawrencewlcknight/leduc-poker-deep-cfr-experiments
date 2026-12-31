"""Two-seat exact returns and variation across reusable training seeds."""

from itertools import product

import numpy as np

from deep_cfr_poker.evaluation import exact_seat_averaged_value

from .config import PAPER, SELECTED


def play(game, policies, seeds):
    """A is always the selected 48-hour policy, including when A plays second."""
    if set(policies) != set(product((SELECTED, PAPER), seeds)):
        raise ValueError("Expected exactly one policy per method and seed")
    rows = []
    for i, j in product(seeds, repeat=2):
        ev = exact_seat_averaged_value(game, policies[SELECTED, i], policies[PAPER, j])
        rows.append(dict(selected_seed=i, paper_seed=j, **ev))
    return rows


def payoff_matrix(rows, seeds):
    by_seed = {(r["selected_seed"], r["paper_seed"]): r["A_EV_seat_averaged"] for r in rows}
    if len(rows) != len(by_seed) or set(by_seed) != set(product(seeds, repeat=2)):
        raise ValueError("Missing, unexpected or duplicate seed pairing")
    matrix = np.array([[by_seed[i, j] for j in seeds] for i in seeds], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite return")
    return matrix


def summarise(rows, seeds):
    """Give all ordered pairs equal weight and resample the training labels jointly."""
    matrix = payoff_matrix(rows, seeds)
    n = len(seeds)
    # As in the SD-CFR comparison, a draw selects entire rows AND columns.
    # Enumerate all n^n draws, so there is no simulation error in this bootstrap.
    draws = np.array(list(product(range(n), repeat=n)))
    boot = matrix[draws[:, :, None], draws[:, None, :]].mean(axis=(1, 2))
    low, high = np.percentile(boot, [2.5, 97.5])
    return dict(
        pairings=n * n, seat_evaluations=2 * n * n,
        mean_antes_per_hand=float(matrix.mean()),
        selected_wins=int((matrix > 0).sum()), paper_wins=int((matrix < 0).sum()),
        ties=int((matrix == 0).sum()), matched_seed_mean=float(matrix.diagonal().mean()),
        bootstrap=dict(method="Paired seed labels resampled on both axes", draws=len(boot),
                       se=float(boot.std()), ci95_low=float(low), ci95_high=float(high)),
    )


def plot_returns(rows, seeds, path, *, sampled=False):
    """Annotate every signed return and the averages over opposing policies."""
    from deep_cfr_poker.plotting import format_chart_title
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    matrix = payoff_matrix(rows, seeds)
    n = len(seeds)
    values = np.column_stack((matrix, matrix.mean(axis=1)))
    values = np.vstack((values, values.mean(axis=0)))
    scale = np.max(np.abs(matrix)) or 1
    palette = LinearSegmentedColormap.from_list("payoff", ["#a53515", "#f9f7f1", "#006761"])
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    fig.subplots_adjust(left=.16, right=.98, top=.71, bottom=.11)
    fig.text(.50, .936, format_chart_title("Head-to-head returns", game_name="leduc_poker"),
             fontsize=17, weight="bold", ha="center", color="#132f40")
    subtitle = (f"Selected policy return in antes per hand over {sum(r['hands'] for r in rows):,} sampled hands"
                if sampled else "Expected return to the selected policy in antes per hand, averaged over both seats")
    fig.text(.50, .877, subtitle,
             fontsize=11, ha="center", color="#405567")
    ax.axis("off")
    ax.set_xlim(-.5, n + .5)
    ax.set_ylim(n + .5, -.5)
    ax.text(.5, 1.135, "Paper-derived policy seed (120 active hours)", transform=ax.transAxes,
            ha="center", color="#21364a", weight="bold", fontsize=11)
    ax.text(-.15, .5, "Selected policy seed (48 solver hours)", transform=ax.transAxes,
            rotation=90, ha="center", va="center", color="#21364a", weight="bold", fontsize=11)
    for k, label in enumerate([*seeds, "Mean"]):
        ax.text(k, 1.06, label, transform=ax.get_xaxis_transform(), ha="center",
                va="center", weight="bold", color="#22384a")
        ax.text(-.02, k, label, transform=ax.get_yaxis_transform(), ha="right",
                va="center", weight="bold", color="#22384a")
    for (i, j), value in np.ndenumerate(values):
        marginal = n in (i, j)
        fill = "#e7edf1" if marginal else palette(.5 + .5 * value / scale)
        ink = "white" if not marginal and abs(value) / scale > .69 else "#102735"
        if i == j == n:
            fill, ink = "#19364b", "white"
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=fill, ec="white", lw=2))
        ax.text(j, i, f"{value:+.5f}", ha="center", va="center", color=ink,
                fontsize=11, weight="bold" if marginal else "normal")
    fig.text(.5, .035, "Positive returns favour the selected policy. Negative returns favour the paper-derived policy.",
             ha="center", color="#405567", fontsize=10)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
