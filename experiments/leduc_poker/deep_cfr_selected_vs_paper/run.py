"""Play the selected 48-hour and paper-derived 120-hour Deep CFR policies in Leduc."""

import argparse
import logging
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pyspiel
import torch

from deep_cfr_poker.experiment_utils import (
    configure_run_logging,
    create_run_dir,
    write_experiment_metadata,
)
from deep_cfr_poker.snapshots import LoadedPolicy
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import (
    _exact_metrics,
    load_policy_table,
    read_json,
    save_policy_table,
    sha256,
    write_csv,
    write_json,
)

from . import sampled
from .analysis import play, plot_returns, summarise
from .config import EXPERIMENT_ID, HOURS, PAPER, SEEDS, SELECTED, SOURCE_FILE, sources

LOG = logging.getLogger(__name__)


def input_path(inputs, row):
    return inputs / Path(row["uri"].partition("#")[0]).name


def prepare(game, path, row, output):
    """Verify bytes before deserialisation, then check the actual policy used in play."""
    if path.stat().st_size != row["size_bytes"] or sha256(path) != row["sha256"]:
        raise ValueError(f"Policy size or SHA-256 mismatch for {path}")
    seed, iteration = row["seed"], row["iteration"]
    if row["experiment"] == SELECTED:
        policy = LoadedPolicy(game, path)
        meta = policy.metadata
        if (meta["game"] != "leduc_poker" or meta["type"] != "deep_cfr_policy_snapshot"
                or meta["seed"] != seed or meta["checkpoint_iteration"] != iteration):
            raise ValueError(f"Wrong selected snapshot for seed {seed}")
        # Tabulate the fitted strategy once, applying softmax only to legal actions.
        table = output / "policy_tables" / f"selected_seed_{seed}.json"
        save_policy_table(game, policy, table, row)
    else:
        table = path
        meta = read_json(table)["metadata"]
        if (any(meta[k] != row[k] for k in ("seed", "iteration", "nodes_touched"))
                or not math.isclose(meta["active_training_seconds"] / 3600, row["training_hours"],
                                    abs_tol=1e-10, rel_tol=0)):
            raise ValueError(f"Wrong paper-derived table for seed {seed}")
    tabular = load_policy_table(table, game)
    metrics = _exact_metrics(game, tabular)
    if not math.isclose(metrics["exploitability"], row["exploitability"], rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"Exploitability mismatch for {path}")
    check = dict(experiment=row["experiment"], seed=seed, iteration=iteration,
                 training_hours=row["training_hours"], nodes_touched=row["nodes_touched"],
                 expected_exploitability=row["exploitability"], **metrics,
                 table_sha256=sha256(table))
    return tabular, check


def run(inputs, output, seeds=SEEDS, *, fetch=False, mode="exact",
        pairs_per_match=sampled.PAIRS_PER_MATCH, match_seed=sampled.MATCH_SEED):
    if mode not in ("sampled", "exact"):
        raise ValueError("Choose sampled or exact play")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError(f"Provide distinct seed labels from {SEEDS}")
    records = [r for r in sources() if r["seed"] in seeds]
    missing = [r["uri"] for r in records if not input_path(inputs, r).is_file()]
    if missing and not fetch:
        raise FileNotFoundError(f"Missing {len(missing)} policies in {inputs}. Use --fetch.")
    if missing:
        inputs.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", "--no-clobber", *missing, str(inputs)], check=True)

    torch.set_num_threads(1)
    game = pyspiel.load_game("leduc_poker")
    analysis = output / "analysis"
    analysis.mkdir(parents=True, exist_ok=False)
    write_json(analysis / "sources.json", records)
    policies, checks = {}, []
    for row in records:
        key = row["experiment"], row["seed"]
        policies[key], check = prepare(game, input_path(inputs, row), row, output)
        checks.append(check)
        LOG.info("Verified experiment %s seed %s iteration %d, exploitability %.8f",
                 *key, row["iteration"], check["exploitability"])
    write_csv(analysis / "policy_checks.csv", checks)

    config = dict(experiment_id=EXPERIMENT_ID, game_name="leduc_poker",
                  selected_solver_hours=HOURS[SELECTED], paper_active_hours=HOURS[PAPER],
                  source_manifest_sha256=sha256(SOURCE_FILE))
    if mode == "sampled":
        config.update(mode=mode, pairs_per_match=pairs_per_match, match_seed=match_seed,
                      block_size=sampled.BLOCK_SIZE, rng="NumPy PCG64")
        method = "Sampled hands with duplicate deals, shared action draws and exchanged seats"
        rows, blocks, examples = sampled.play(game, policies, seeds, pairs_per_match, match_seed)
        write_csv(analysis / "match_blocks.csv", blocks)
        write_csv(analysis / "sample_hands.csv", examples)
        result = summarise(rows, seeds)
        result.update(sampled.match_totals(rows))
        LOG.info("%d sampled hands, %d duplicate pairs, net %d antes",
                 result["hands"], result["pairs"], result["net_antes"])
    else:
        method = "Exact OpenSpiel expected return averaged over both seats"
        rows = play(game, policies, seeds)
        result = summarise(rows, seeds)
    write_csv(analysis / "head_to_head.csv", rows)
    plot_returns(rows, seeds, analysis / "head_to_head.png", sampled=mode == "sampled")
    write_experiment_metadata(
        output, config=config, seeds=seeds, completed_seeds=seeds,
        extra=dict(status="complete", python=sys.version.split()[0],
                   versions={pkg: version(pkg) for pkg in ("open_spiel", "torch", "numpy")}),
    )
    summary = dict(**config, seeds=list(seeds), full_comparison=set(seeds) == set(SEEDS),
                   method=method,
                   units="antes per hand, positive for the selected configuration (A)", **result)
    write_json(output / "aggregate_summary.json", summary)
    LOG.info("Selected vs paper-derived: %+.8f antes/hand, %d positive pairings of %d",
             result["mean_antes_per_hand"], result["selected_wins"], result["pairings"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("outputs/exp40-inputs"))
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned policies from GCS")
    parser.add_argument("--mode", choices=("exact", "sampled"), default="exact")
    parser.add_argument("--pairs-per-match", type=int, help="Deals per seed pairing, each played twice")
    parser.add_argument("--match-seed", type=int, help="Random seed for sampled play")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output-root", type=Path, default=Path("outputs"))
    dest.add_argument("--run-dir", "--output", type=Path, help="Use a fresh or empty directory")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="Comma-separated seed labels")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    seeds = tuple(map(int, args.seeds.split(",")))
    if args.mode == "exact" and (args.pairs_per_match is not None or args.match_seed is not None):
        parser.error("Use --mode sampled to specify a hand budget or random seed")
    options = {k: v for k, v in vars(args).items() if k in ("pairs_per_match", "match_seed")
               and v is not None}
    name = "exp40-deep-cfr-sampled" if args.mode == "sampled" else "exp40-deep-cfr-h2h"
    output = args.run_dir or create_run_dir(args.output_root, name)
    if output.exists() and any(output.iterdir()):
        parser.error(f"Refusing to overwrite results in {output}")
    configure_run_logging(output, verbose=args.verbose)
    LOG.info("Writing results to %s", output)
    run(args.inputs, output, seeds, fetch=args.fetch, mode=args.mode, **options)


if __name__ == "__main__":
    main()
