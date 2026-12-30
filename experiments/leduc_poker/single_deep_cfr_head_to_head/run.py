"""Reconstruct and compare archived SD-CFR endpoints. No learning or sampled hands."""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import multiprocessing
import shutil
import subprocess
import time
from pathlib import Path

import pyspiel
import torch

from deep_cfr_poker.sd_cfr import SDCFRArchive, exact_average_policy
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import (
    _exact_metrics, load_policy_table, read_json, save_policy_table, sha256, write_csv, write_json,
)
from .analysis import play, summarise
from .config import EXPERIMENT_ID, METHODS, SEEDS, SOURCE_FILE, sources


def input_path(root, row):
    return root / f"exp{row['experiment']}" / Path(row["uri"].split("#")[0]).name


def table_path(root, exp, seed):
    return root / "policy_tables" / f"exp{exp}_seed_{seed}.json"


def verify(path, row):
    # The adapted archives are torch files. Authenticate their exact bytes before loading.
    if path.stat().st_size != row["size_bytes"] or sha256(path) != row["sha256"]:
        raise ValueError(f"Source size or SHA-256 mismatch for {path}")


def fetch_source(path, row):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["gcloud", "storage", "cp", row["uri"], str(partial)], check=True)
        verify(partial, row)
        partial.replace(path)
    else:
        verify(path, row)


def adapted_policy(game, archive, row):
    metadata = archive.metadata
    if (archive.game_name != "leduc_poker" or archive.num_players != 2
            or metadata.get("seed") != row["seed"]
            or metadata.get("experiment_id") != row["experiment"]
            or metadata.get("primary_weighting") != "uniform"):
        raise ValueError("Wrong archive identity or weighting")
    expected = range(1, row["iteration"] + 1)
    for entries in archive.entries_by_player.values():
        if len(entries) != len(expected) or any(e.iteration != i for e, i in zip(entries, expected)):
            raise ValueError("Incomplete or incorrect endpoint history")
    # Average each strategy using its own reach to the information set, as in 29 and 30.
    return exact_average_policy(game, archive, checkpoint=row["iteration"], weighting="uniform")


def prepare(task):
    row, inputs, output, fetch = task
    torch.set_num_threads(1)
    exp, seed = row["experiment"], row["seed"]
    started = time.monotonic()
    path = input_path(inputs, row)
    print(f"Preparing {exp}/{seed}", flush=True)
    if fetch:
        fetch_source(path, row)
    else:
        verify(path, row)
    game = pyspiel.load_game("leduc_poker")
    dest = table_path(output, exp, seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if exp == 32:
        # The saved behavioural policy already incorporates Steinberger's linear weights.
        metadata = read_json(path)["metadata"]
        if any(metadata[k] != row[k] for k in ("seed", "iteration", "nodes_touched",
                                               "active_training_seconds")):
            raise ValueError(f"Incorrect reference endpoint for seed {seed}")
        shutil.copyfile(path, dest)
    else:
        candidate = adapted_policy(game, SDCFRArchive.load(path), row)
        save_policy_table(game, candidate, dest, row)
    # Re-read every table to check the legal action mask and the actual policy used in play.
    metrics = _exact_metrics(game, load_policy_table(dest, game))
    observed = metrics["exploitability"]
    if not math.isclose(observed, row["exploitability"], rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"Exploitability mismatch for {exp}/{seed}: "
                         f"{observed} vs {row['exploitability']}")
    print(f"Verified {exp}/{seed} exploitability {observed:.8f}", flush=True)
    return dict(experiment=exp, seed=seed, iteration=row["iteration"], weighting=row["weighting"],
                active_hours=row["active_training_seconds"]/3600,
                expected_exploitability=row["exploitability"], **metrics,
                table_sha256=sha256(dest), preparation_seconds=time.monotonic()-started)


def run(inputs, output, *, workers=1, fetch=False):
    started = time.monotonic()
    records = sources()
    output.mkdir(parents=True, exist_ok=False)
    analysis = output / "analysis"
    write_json(analysis / "sources.json", records)
    # Load large histories in separate short-lived processes. Only tables survive into play.
    tasks = [(row, inputs, output, fetch) for row in
             sorted(records, key=lambda row: -row["size_bytes"])]
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        checks = list(pool.imap_unordered(prepare, tasks, chunksize=1))
    checks.sort(key=lambda row: (row["experiment"], row["seed"]))
    write_csv(analysis / "policy_checks.csv", checks)
    game = pyspiel.load_game("leduc_poker")
    policies = {(r["experiment"], r["seed"]):
                load_policy_table(table_path(output, r["experiment"], r["seed"]), game)
                for r in checks}
    before_play = time.monotonic()
    rows = play(game, policies)
    pairs, standings = summarise(rows)
    write_csv(analysis / "head_to_head.csv", rows)
    write_csv(analysis / "pairwise_summary.csv", pairs)
    write_csv(analysis / "standings.csv", standings)
    report = dict(experiment_id=EXPERIMENT_ID, game=str(game), training_hours=36,
                  source_manifest_sha256=sha256(SOURCE_FILE), seeds=SEEDS, methods=METHODS,
                  policies=len(checks), pairings=len(rows), seat_evaluations=2*len(rows),
                  method="Exact expected payoff, both seats equally weighted, no sampled hands",
                  units="antes per hand, positive for A", pairs=pairs, standings=standings,
                  intervals="Pointwise 95% percentile bootstrap over 5^5 paired seed draws",
                  versions={k: importlib.metadata.version(k) for k in ("open_spiel", "torch", "numpy")},
                  play_seconds=time.monotonic()-before_play, total_seconds=time.monotonic()-started)
    write_json(analysis / "summary.json", report)
    for r in pairs:
        print(f"Exp {r['experiment_a']} vs {r['experiment_b']}: "
              f"{r['a_mean_antes_per_hand']:+.7f} antes/hand "
              f"[{r['ci95_low']:+.7f}, {r['ci95_high']:+.7f}]")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Local archive cache")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing inputs from Cloud Storage")
    args = parser.parse_args()
    run(args.inputs, args.output, workers=args.workers, fetch=args.fetch)


if __name__ == "__main__":
    main()
