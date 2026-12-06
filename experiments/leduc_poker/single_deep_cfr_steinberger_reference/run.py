"""Train and resume the author SD-CFR recipe; evaluate exact historical mixtures.

The default budget is 36 active training hours per seed, matching Experiment 31.
This is a local study duration; the author's script sets n_iterations=None. Active time includes collection,
advantage fitting and historical-network capture, with evaluation and I/O separate.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import logging
import math
import os
import platform
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from deep_cfr_poker.experiment_utils import configure_run_logging
from deep_cfr_poker.steinberger_sd_cfr import SteinbergerSDCFRSolver
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import (
    atomic_torch_save, compare_policies, load_policy_table, read_json,
    save_policy_table, sha256, write_csv, write_json, _exact_metrics, _sync,
)
from .config import (
    AUTHOR_URL, DEFAULT_TRAINING_HOURS, DEFAULT_SEED, DEFAULT_SEEDS, EXPERIMENT_ID,
    EXPERIMENT_NAME, PAPER_URL, POKERRL_URL, RECORDING_CONFIG, build_config,
)

LOGGER = logging.getLogger(__name__)
REPOSITORY = Path(__file__).resolve().parents[3]
CHECKPOINT_TYPE = "steinberger_sd_cfr_training_state"
ARCHIVE_TYPE = "steinberger_sd_cfr_policy_archive"
SCHEMA_VERSION = 2


def software_metadata():
    versions = {}
    for package in ("torch", "numpy", "open_spiel", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    def git(*args):
        result = subprocess.run(["git", "-C", str(REPOSITORY), *args],
                                capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    sources = [Path(__file__), Path(__file__).with_name("config.py"),
               REPOSITORY / "experiments/leduc_poker/deep_cfr_paper_fhp_36h/run.py",
               REPOSITORY / "deep_cfr_poker/sd_cfr.py",
               REPOSITORY / "deep_cfr_poker/evaluation.py",
               *sorted((REPOSITORY / "deep_cfr_poker").glob("steinberger*.py"))]
    return {"python": sys.version, "platform": platform.platform(), "versions": versions,
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "source_sha256": {str(p.relative_to(REPOSITORY)): sha256(p) for p in sources},
            "cpu_count": os.cpu_count()}


def validate_resume_environment(saved, current):
    for package in ("torch", "numpy", "open_spiel", "scipy"):
        if saved["versions"][package] != current["versions"][package]:
            raise ValueError(f"Resume requires the recorded {package} version")
    if saved["source_sha256"] != current["source_sha256"]:
        raise ValueError("Resume learner or recording source has changed; use the recorded revision")


def _write_analysis(output_dir, state):
    rows = state["metrics"]
    write_json(output_dir / "analysis/checkpoint_metrics.json", rows)
    write_csv(output_dir / "analysis/checkpoint_metrics.csv", rows)
    write_csv(output_dir / "checkpoint_curves.csv", rows)
    write_csv(output_dir / "analysis/iteration_metrics.csv", state["iterations"])
    fields = ("iteration", "alternating_player_updates", "nodes_touched",
              "active_training_seconds", "training_hours", "nash_conv", "exploitability",
              "exploitability_milliantes_per_game", "average_policy_value", "total_training_seconds")
    temporary = output_dir / "multiseed_curves.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, seed=np.asarray([state["seed"]], dtype=np.int64),
                            **{key: np.asarray([row[key] for row in rows]) for key in fields})
    temporary.replace(output_dir / "multiseed_curves.npz")


def _record_policy(solver, state, output_dir, *, reasons, times, nodes):
    iteration = solver.completed_iterations
    coordinates = {"seed": state["seed"], "iteration": iteration,
                   "alternating_player_updates": 2 * iteration,
                   "nodes_touched": solver.nodes_touched,
                   "advantage_gradient_steps": solver.advantage_gradient_steps,
                   "active_training_seconds": state["active_training_seconds"]}
    started = time.perf_counter()
    average = solver.exact_average_policy()
    reconstruction_seconds = time.perf_counter() - started
    state["policy_reconstruction_seconds"] += reconstruction_seconds
    table_relative = f"policy_tables/seed_{state['seed']}_iter_{iteration}.json"
    started = time.perf_counter()
    table = save_policy_table(solver.game, average, output_dir / table_relative, coordinates)
    state["persistence_seconds"] += time.perf_counter() - started
    started = time.perf_counter()
    exact = _exact_metrics(solver.game, table)
    exact["exploitability_milliantes_per_game"] = 1000 * exact["exploitability"]
    evaluation_seconds = time.perf_counter() - started
    state["evaluation_seconds"] += evaluation_seconds
    row = {**coordinates, "training_hours": state["active_training_seconds"] / 3600,
           "checkpoint_id": f"iteration_{iteration}", "reasons": reasons,
           "crossed_time_boundaries_seconds": times, "crossed_node_boundaries": nodes,
           "is_12h_endpoint": 12 * 3600 in times, "is_24h_endpoint": 24 * 3600 in times,
           "is_36h_endpoint": 36 * 3600 in times, "is_node_15m_endpoint": 15_000_000 in nodes,
           "is_training_budget_endpoint": "training_budget" in reasons,
           "max_iterations": state["max_iterations"],
           "requested_training_hours": state["requested_training_hours"], **exact,
           "policy_fitting_seconds": 0.0, "cumulative_policy_fitting_seconds": 0.0,
           "policy_reconstruction_seconds": reconstruction_seconds,
           "total_training_seconds": state["active_training_seconds"],
           "evaluation_seconds": evaluation_seconds, "policy_table_path": table_relative,
           "policy_table_sha256": sha256(output_dir / table_relative)}
    state["metrics"].append(row)
    _write_analysis(output_dir, state)
    LOGGER.info("Checkpoint seed=%s iteration=%s hours=%.4f nodes=%s exploitability=%.8f",
                state["seed"], iteration, row["training_hours"], solver.nodes_touched,
                row["exploitability"])


def _save_training_state(solver, state, output_dir, *, endpoint=False):
    path = output_dir / "checkpoints/latest.pt"
    started = time.perf_counter()
    state["last_full_checkpoint_seconds"] = state["active_training_seconds"]
    if endpoint:
        canonical = path.parent / f"seed_{state['seed']}_iter_{solver.completed_iterations}_full.pt"
        state["end_checkpoint"] = str(canonical.relative_to(output_dir))
    atomic_torch_save(path, {"type": CHECKPOINT_TYPE, "version": SCHEMA_VERSION,
                            "solver": solver.state_dict(), "run": state})
    if endpoint:
        if not canonical.exists():
            os.link(path, canonical)
        if state["active_training_seconds"] >= state["requested_training_hours"] * 3600:
            alias = path.parent / f"end_{state['requested_training_hours']:g}h.pt"
            if not alias.exists():
                os.link(path, alias)
    state["persistence_seconds"] += time.perf_counter() - started
    write_json(path.parent / "latest.json", {
        "path": "latest.pt", "seed": state["seed"], "iteration": solver.completed_iterations,
        "nodes_touched": solver.nodes_touched,
        "active_training_seconds": state["active_training_seconds"], "resumable": True,
        "format_version": SCHEMA_VERSION, "retains_all_historical_networks": True})


def run_training(*, output_dir, seed=DEFAULT_SEED, iterations=None,
                 training_hours=DEFAULT_TRAINING_HOURS, resume=False, smoke=False, device="cpu",
                 torch_num_threads=None, sync_uri=None, max_iterations=None,
                 checkpoint_interval_seconds=None):
    """One seed; active-hour target and optional pilot iteration cap are cumulative.

    ``iterations`` is a compatibility alias for ``max_iterations``. Reaching an
    iteration cap does not mark the requested training-hour budget complete.
    """
    output_dir = Path(output_dir).resolve()
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    if iterations is not None:
        if max_iterations is not None and iterations != max_iterations:
            raise ValueError("iterations and max_iterations must agree when both are supplied")
        max_iterations = iterations
    if training_hours is None or not math.isfinite(training_hours) or training_hours <= 0:
        raise ValueError("training_hours must be positive and finite")
    training_hours = float(training_hours)
    if max_iterations is not None and (int(max_iterations) != max_iterations or max_iterations < 1):
        raise ValueError("max_iterations must be a positive integer")
    if sync_uri is not None and (not sync_uri.startswith("gs://") or
                                len(sync_uri.removeprefix("gs://").split("/")) < 2):
        raise ValueError("sync_uri must be a gs://bucket/run-prefix URI")
    config = build_config(smoke=smoke, torch_num_threads=torch_num_threads)
    recording = deepcopy(RECORDING_CONFIG)
    if smoke:
        recording.update(evaluation_interval_iterations=1, node_checkpoints=[1, 50, 100])
    if checkpoint_interval_seconds is not None:
        if not math.isfinite(checkpoint_interval_seconds) or checkpoint_interval_seconds <= 0:
            raise ValueError("checkpoint interval must be positive and finite")
        recording["checkpoint_interval_seconds"] = float(checkpoint_interval_seconds)
    checkpoint = output_dir / "checkpoints/latest.pt"
    started = time.perf_counter()
    provenance = software_metadata()
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No resumable learner state: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("type") != CHECKPOINT_TYPE or payload.get("version") != SCHEMA_VERSION:
            raise ValueError("Unsupported full training checkpoint")
        state = payload["run"]
        if state["seed"] != seed or state["training_config"] != config:
            raise ValueError("Resume seed and learning configuration must match the saved run")
        if state["recording_config"] != recording or state["smoke"] != bool(smoke):
            raise ValueError("Resume must retain the original recording configuration and smoke status")
        if training_hours < state["requested_training_hours"]:
            raise ValueError("The cumulative training-hour target cannot decrease on resume")
        validate_resume_environment(state["provenance"], provenance)
        if state["sessions"][-1]["device"] != device:
            raise ValueError("Resume must use the original device type")
        solver = SteinbergerSDCFRSolver(config, seed, device=device)
        solver.load_state_dict(payload["solver"])
        del payload
        state["resume_count"] += 1
    else:
        if checkpoint.exists() or (output_dir / "experiment_metadata.json").exists():
            raise FileExistsError("Run already exists; use --resume or a new output directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        solver = SteinbergerSDCFRSolver(config, seed, device=device)
        state = {"seed": seed, "smoke": bool(smoke), "training_config": config,
                 "recording_config": recording, "active_training_seconds": 0.0,
                 "policy_reconstruction_seconds": 0.0, "evaluation_seconds": 0.0,
                 "persistence_seconds": 0.0, "sync_seconds": 0.0,
                 "completed_session_wall_seconds": 0.0, "last_full_checkpoint_seconds": 0.0,
                 "next_time_boundary": recording["checkpoint_interval_seconds"],
                 "remaining_node_boundaries": list(recording["node_checkpoints"]),
                 "metrics": [], "iterations": [], "resume_count": 0,
                 "provenance": provenance, "sessions": []}
    state.update(max_iterations=max_iterations, requested_training_hours=training_hours)
    # A complete final iteration may overshoot the old target. Associate newly
    # relevant boundaries with its saved policy when extending the time budget.
    if resume and state["metrics"]:
        prior = state["metrics"][-1]
        while (state["next_time_boundary"] <= state["active_training_seconds"]
               and state["next_time_boundary"] <= training_hours * 3600):
            prior["crossed_time_boundaries_seconds"].append(state["next_time_boundary"])
            state["next_time_boundary"] += recording["checkpoint_interval_seconds"]
        for hours in (12, 24, 36):
            prior[f"is_{hours}h_endpoint"] = hours * 3600 in prior["crossed_time_boundaries_seconds"]
    state["sessions"].append({"started_utc": datetime.now(timezone.utc).isoformat(),
                              "resume": bool(resume), "device": device,
                              "max_iterations": max_iterations, "target_training_hours": training_hours,
                              "software": provenance})
    metadata = {"experiment_id": EXPERIMENT_ID, "experiment_name": EXPERIMENT_NAME,
                "status": "running", "seeds": [seed], "completed_seeds": [], "smoke": smoke,
                "training_config": config, "recording_config": recording,
                "max_iterations": max_iterations, "requested_training_hours": training_hours,
                "sources": [PAPER_URL, AUTHOR_URL, POKERRL_URL],
                "stopping_budget_provenance": "local active-training-time budget; author Leduc script uses n_iterations=None",
                "fidelity": solver.fidelity_metadata(), "provenance": state["provenance"],
                "sessions": state["sessions"],
                "clock_definition": "active=traversal+advantage fitting+history capture; mixture "
                    "reconstruction, evaluation, persistence and upload recorded separately",
                "metric_definition": "OpenSpiel NashConv and NashConv/2 exploitability in native "
                    "Leduc payoff units (antes/game); exploitability_milliantes_per_game="
                    "1000*exploitability; average_policy_value is player-0 self-play value",
                "node_definition": "recursive training traversal visits including chance and terminal; "
                    "evaluation adds no training nodes"}
    write_json(output_dir / "experiment_metadata.json", metadata)
    if not resume:
        _save_training_state(solver, state, output_dir)
    target_seconds = training_hours * 3600
    while state["active_training_seconds"] < target_seconds:
        if max_iterations is not None and solver.completed_iterations >= max_iterations:
            break
        tick = time.perf_counter()
        diagnostics = solver.train_iteration()
        if device.startswith("cuda"):
            torch.cuda.synchronize(solver.device)
        duration = time.perf_counter() - tick
        state["active_training_seconds"] += duration
        state["iterations"].append({**diagnostics, "seed": seed,
                                    "active_training_seconds": state["active_training_seconds"],
                                    "iteration_seconds": duration})
        times = []
        while (state["active_training_seconds"] >= state["next_time_boundary"]
               and state["next_time_boundary"] <= target_seconds):
            times.append(state["next_time_boundary"])
            state["next_time_boundary"] += recording["checkpoint_interval_seconds"]
        nodes = [n for n in state["remaining_node_boundaries"] if n <= solver.nodes_touched]
        state["remaining_node_boundaries"] = [n for n in state["remaining_node_boundaries"] if n > solver.nodes_touched]
        complete = state["active_training_seconds"] >= target_seconds
        limited = max_iterations is not None and solver.completed_iterations >= max_iterations
        reasons = (["first_iteration"] if not state["metrics"] else [])
        interval = recording["evaluation_interval_iterations"]
        reasons += (["iteration_interval"] if interval is not None and solver.completed_iterations % interval == 0 else [])
        reasons += (["time"] if times else []) + (["nodes"] if nodes else [])
        reasons += (["training_budget"] if complete else [])
        reasons += (["iteration_limit"] if limited else [])
        if reasons:
            _record_policy(solver, state, output_dir, reasons=reasons, times=times, nodes=nodes)
        full_due = state["active_training_seconds"] - state["last_full_checkpoint_seconds"] >= recording["full_checkpoint_interval_seconds"]
        # Final/pilot state is saved once below, after final archive and analysis.
        if full_due and not (complete or limited):
            _save_training_state(solver, state, output_dir)
            tick = time.perf_counter()
            _sync(output_dir, sync_uri)
            state["sync_seconds"] += time.perf_counter() - tick
    complete = state["active_training_seconds"] >= target_seconds
    status = "complete" if complete else "iteration_limit_reached"
    archive_relative = f"archives/seed_{seed}_iter_{solver.completed_iterations}.pt"
    tick = time.perf_counter()
    atomic_torch_save(output_dir / archive_relative, {
        "type": ARCHIVE_TYPE, "version": SCHEMA_VERSION,
        "solver_archive": solver.archive_state_dict(), "seed": seed,
        "completed_iterations": solver.completed_iterations})
    state["persistence_seconds"] += time.perf_counter() - tick
    state["completed_session_wall_seconds"] += time.perf_counter() - started
    _write_analysis(output_dir, state)
    _save_training_state(solver, state, output_dir, endpoint=True)
    row = state["metrics"][-1] if state["metrics"] else {}
    summary = {"status": status, "experiment_id": EXPERIMENT_ID, "seed": seed, "smoke": smoke,
               "max_iterations": max_iterations, "requested_training_hours": training_hours,
               "iteration": solver.completed_iterations, "alternating_player_updates": 2 * solver.completed_iterations,
               "nodes_touched": solver.nodes_touched, "advantage_gradient_steps": solver.advantage_gradient_steps,
               "active_training_seconds": state["active_training_seconds"],
               "training_hours": state["active_training_seconds"] / 3600,
               "total_training_seconds": state["active_training_seconds"], "policy_fitting_seconds": 0.0,
               **{key: state[key] for key in ("policy_reconstruction_seconds", "evaluation_seconds",
                   "persistence_seconds", "sync_seconds", "completed_session_wall_seconds", "resume_count")},
               "num_checkpoints": len(state["metrics"]), "latest_checkpoint_path": "checkpoints/latest.pt",
               "end_checkpoint_path": state["end_checkpoint"], "policy_archive_path": archive_relative,
               "policy_archive_sha256": sha256(output_dir / archive_relative),
               **{key: row.get(key) for key in ("nash_conv", "exploitability", "exploitability_milliantes_per_game", "average_policy_value", "policy_table_path")}}
    write_json(output_dir / "analysis/training_summary.json", summary)
    write_csv(output_dir / "seed_summary.csv", [summary])
    metadata.update(status=status, completed_seeds=[seed] if complete else [])
    write_json(output_dir / "experiment_metadata.json", metadata)
    _sync(output_dir, sync_uri)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    destination = train.add_mutually_exclusive_group()
    destination.add_argument("--output-dir", "--run-dir", type=Path, dest="output_dir")
    destination.add_argument("--output-root", type=Path, default=Path("outputs"))
    seeds = train.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    train.add_argument("--training-hours", type=float, help="Cumulative active training hours; default 36")
    train.add_argument("--max-iterations", "--iterations", dest="max_iterations", type=int,
                       help="Optional cumulative pilot iteration cap; no limit by default")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    train.add_argument("--torch-num-threads", type=int)
    train.add_argument("--sync-uri")
    train.add_argument("--verbose", action="store_true")
    compare = commands.add_parser("compare")
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--opponent", type=Path, action="append", required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare_policies(candidate=args.candidate, opponents=args.opponent, output=args.output)
    try:
        selected = [args.seed] if args.seed is not None else [int(x) for x in args.seeds.split(",")]
        if not selected or len(set(selected)) != len(selected) or any(not 0 <= s < 2**32 for s in selected):
            raise ValueError
    except ValueError:
        parser.error("--seeds must be distinct comma-separated integers in [0, 2**32)")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir/--run-dir")
    root = args.output_dir or args.output_root / f"{EXPERIMENT_NAME}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    hours = args.training_hours if args.training_hours is not None else (0.00001 if args.smoke else DEFAULT_TRAINING_HOURS)
    iteration_cap = args.max_iterations if args.max_iterations is not None else (2 if args.smoke else None)
    summaries = []
    for seed in selected:
        run_dir = root / f"seed_{seed}" if len(selected) > 1 else root
        run_dir.mkdir(parents=True, exist_ok=True)
        configure_run_logging(run_dir, verbose=args.verbose)
        try:
            summaries.append(run_training(
                output_dir=run_dir, seed=seed, training_hours=hours,
                resume=args.resume, smoke=args.smoke, device=args.device,
                torch_num_threads=args.torch_num_threads,
                sync_uri=f"{args.sync_uri.rstrip('/')}/seed_{seed}" if args.sync_uri and len(selected) > 1 else args.sync_uri,
                max_iterations=iteration_cap))
        except Exception as error:
            LOGGER.exception("Experiment 32 failed; completed checkpoints remain available")
            write_json(run_dir / "failed_seeds.json", [{"seed": seed, "error": str(error)}])
            raise
        (run_dir / "failed_seeds.json").unlink(missing_ok=True)
    if len(selected) > 1:
        write_csv(root / "seed_summary.csv", summaries)
        write_json(root / "multiseed_summary.json", summaries)
    return summaries


if __name__ == "__main__":
    main()
