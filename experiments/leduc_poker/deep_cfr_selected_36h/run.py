"""Time-budgeted selected Deep CFR, exact metrics, and resumable learner state.

Each solve block ends at a common policy-fitting/evaluation boundary. Thus
splitting the loop preserves training RNG and update schedules. Unlike calling
solve for single iterations, this does not force extra average-policy fits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/exp33-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/exp33-cache")

import pyspiel
import torch

from deep_cfr_poker.experiment_utils import make_solver
from deep_cfr_poker.seeding import set_seed
from .config import build_config, EXPERIMENT_ID, PRODUCTION_SEEDS
from .memory import memory_monitor

LOGGER = logging.getLogger(__name__)
FORMAT = "deep_cfr_selected_36h_v1"


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def provenance():
    root = Path(__file__).resolve().parents[3]
    paths = [*sorted((root / "deep_cfr_poker").glob("*.py")),
             *sorted((root / "experiments").rglob("*.py"))]
    return {
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("torch", "numpy", "open_spiel")},
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in paths},
        "torch_threads": torch.get_num_threads(),
    }


def sync_outputs(output, uri, *, full=False):
    if not uri:
        return
    # Large replay checkpoints upload only when replaced; lightweight progress
    # uploads each block so failures remain observable.
    excluded = r"(^|/).*\.tmp$" if full else r"(^|/)(checkpoints/|.*\.tmp$)"
    subprocess.run(["gcloud", "storage", "rsync", "--recursive",
                    "--exclude=" + excluded, str(output), uri], check=True)


def save_checkpoint(path, solver, state, config, prov):
    LOGGER.info("Saving full checkpoint: iteration=%s training_hours=%.4f",
                solver._iteration - 1, state.get("training_seconds", 0.0) / 3600)
    payload = {"format": FORMAT, "config": config, "provenance": prov,
               "run_state": state,
               "solver": solver.extract_full_model(include_buffers=True,
                                                    include_rng_state=True)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    LOGGER.info("Saved full checkpoint: bytes=%s", path.stat().st_size)


def restore_checkpoint(path, solver, *, seed, config, prov):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    # JSON canonicalization handles tuple/list conversion without weakening checks.
    canonical = lambda x: json.dumps(x, sort_keys=True)
    if payload.get("format") != FORMAT:
        raise ValueError("Not an Experiment 33 full learner checkpoint")
    if canonical(payload["config"]) != canonical(config) or payload["provenance"] != prov:
        raise ValueError("Resume requires identical configuration, sources and runtime")
    state = payload["run_state"]
    saved = payload["solver"]
    if state["seed"] != seed:
        raise ValueError("Resume seed mismatch")
    if any(k not in saved for k in ("strategy_buffer", "advantage_buffers", "rng_state",
                                    "policy_opt_state_dict", "advantage_opt_state_dicts")):
        raise ValueError("Incomplete learner checkpoint: replay, optimizers and RNG required")
    if (saved["iteration"] - 1) % config["num_iterations"]:
        raise ValueError("Checkpoint is not at a complete schedule boundary")
    solver.load_full_model(saved, map_location="cpu")
    return state


def train(*, output_dir, seed, training_hours=36.0, smoke=False, resume=False,
          max_blocks=None, sync_uri=None, checkpoint_hours=6.0, torch_threads=4):
    if not math.isfinite(training_hours) or training_hours <= 0:
        raise ValueError("training_hours must be finite and positive")
    if not math.isfinite(checkpoint_hours) or checkpoint_hours <= 0:
        raise ValueError("checkpoint_hours must be finite and positive")
    if seed not in PRODUCTION_SEEDS or torch_threads < 1:
        raise ValueError("Invalid seed or thread count")
    if max_blocks is not None and max_blocks < 1:
        raise ValueError("max_blocks must be positive")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoints/latest.pt"
    if not resume and (out / "experiment_metadata.json").exists():
        raise FileExistsError("Output already contains a run; use --resume explicitly")
    torch.set_num_threads(torch_threads)
    config = build_config(smoke)
    prov = provenance()
    set_seed(seed)
    solver = make_solver(pyspiel.load_game(config["game_name"]), config)
    state = dict(seed=seed, training_seconds=0.0, completed_blocks=0,
                 rows=[], snapshots=[], next_record_seconds=1800.0,
                 next_full_seconds=checkpoint_hours * 3600,
                 node_15m_recorded=False, iteration_1050_recorded=False,
                 resume_count=0)
    if resume:
        state = restore_checkpoint(checkpoint, solver, seed=seed, config=config, prov=prov)
        state["resume_count"] += 1
    target = training_hours * 3600
    if target <= state["training_seconds"]:
        raise ValueError("Requested cumulative budget has already been reached")
    metadata = dict(experiment_id=EXPERIMENT_ID, seed=seed, smoke=smoke,
                    origin="fresh rerun of Experiment 26 selected configuration",
                    historical_resume=False, config=config, provenance=prov,
                    requested_training_hours=training_hours,
                    clock_definition="elapsed solve blocks including normal policy fitting and original diagnostics; excludes checkpointing, extra recording, and cloud uploads",
                    stopping_rule="first completed 50-iteration block crossing budget (2 in smoke)",
                    status="running")
    write_json(out / "experiment_metadata.json", metadata)
    write_csv(out / "checkpoint_curves.csv", state["rows"])
    if not resume:
        save_checkpoint(checkpoint, solver, state, config, prov)
        sync_outputs(out, sync_uri, full=True)
    session_start = time.perf_counter()
    session_blocks = 0
    try:
        while state["training_seconds"] < target:
            before = int(solver._iteration - 1)
            offset = state["training_seconds"]
            started = time.perf_counter()
            result = solver.solve()
            state["training_seconds"] += time.perf_counter() - started
            state["completed_blocks"] += 1
            session_blocks += 1
            iteration = int(solver._iteration - 1)
            for j, local_iteration in enumerate(result.diagnostics["iteration"]):
                nash = float(result.nash_conv[j])
                value = float(result.average_policy_value[j])
                if not math.isfinite(nash) or not math.isfinite(value):
                    raise RuntimeError("Nonfinite exact policy evaluation")
                state["rows"].append(dict(
                    seed=seed, iteration=before + int(local_iteration),
                    nodes_touched=int(result.nodes_touched[j]),
                    training_hours=(offset + result.diagnostics["wall_clock_seconds"][j]) / 3600,
                    exploitability=nash / 2, nash_conv=nash, average_policy_value=value,
                    policy_training_events=int(result.diagnostics["policy_training_events"][j]),
                    iterations_since_policy_train=int(result.diagnostics["iterations_since_policy_train"][j]),
                ))
            final = state["training_seconds"] >= target
            pilot_stop = max_blocks is not None and session_blocks >= max_blocks
            reasons = []
            if state["training_seconds"] >= state["next_record_seconds"]:
                reasons.append("time")
                while state["training_seconds"] >= state["next_record_seconds"]:
                    state["next_record_seconds"] += 1800.0
            if not state["iteration_1050_recorded"] and iteration == 1050:
                state["iteration_1050_recorded"] = True
                reasons.append("historical_iteration_1050")
            if not state["node_15m_recorded"] and solver._nodes_touched >= 15_000_000:
                state["node_15m_recorded"] = True
                reasons.append("first_block_crossing_15m_nodes")
            if final or pilot_stop or smoke:
                reasons.append("endpoint" if final else "pilot")
            if reasons:
                relative = f"snapshots/seed_{seed}_iter_{iteration}_snapshot.pt"
                solver.save_policy_snapshot(out / relative, seed=seed,
                    target_iteration=iteration, experiment_name=config["experiment_name"],
                    game_name=config["game_name"], solver_config=config)
                state["snapshots"].append(dict(iteration=iteration,
                    training_hours=state["training_seconds"] / 3600,
                    nodes_touched=int(solver._nodes_touched), path=relative, reasons=reasons))
            status = "complete" if final else "pilot_complete" if pilot_stop else "running"
            summary = dict(experiment_id=EXPERIMENT_ID, seed=seed, smoke=smoke,
                status=status, requested_training_hours=training_hours,
                iteration=iteration, nodes_touched=int(solver._nodes_touched),
                training_hours=state["training_seconds"] / 3600,
                exploitability=state["rows"][-1]["exploitability"],
                average_policy_value=state["rows"][-1]["average_policy_value"],
                best_exploitability=min(r["exploitability"] for r in state["rows"]),
                session_elapsed_seconds=time.perf_counter() - session_start,
                resume_count=state["resume_count"],
                buffer_sizes=[len(solver._strategy_memories),
                              *[len(b) for b in solver._advantage_memories]],
                policy_training_events=int(solver._policy_training_events))
            write_csv(out / "checkpoint_curves.csv", state["rows"])
            write_json(out / "policy_inventory.json", state["snapshots"])
            write_json(out / "training_summary.json", summary)
            full = final or pilot_stop or state["training_seconds"] >= state["next_full_seconds"]
            if full:
                while state["training_seconds"] >= state["next_full_seconds"]:
                    state["next_full_seconds"] += checkpoint_hours * 3600
                save_checkpoint(checkpoint, solver, state, config, prov)
                write_json(out / "checkpoints/latest.json", summary)
            metadata["status"] = status
            write_json(out / "experiment_metadata.json", metadata)
            sync_outputs(out, sync_uri, full=full)
            LOGGER.info("seed=%s iteration=%s hours=%.4f nodes=%s exploitability=%.6f status=%s",
                        seed, iteration, summary["training_hours"], solver._nodes_touched,
                        summary["exploitability"], status)
            if final or pilot_stop:
                return summary
    except Exception:
        metadata["status"] = "failed"
        write_json(out / "experiment_metadata.json", metadata)
        LOGGER.exception("Failed; last complete checkpoint is retained")
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=PRODUCTION_SEEDS, required=True)
    p.add_argument("--training-hours", type=float, default=36)
    p.add_argument("--checkpoint-hours", type=float, default=6)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-blocks", type=int)
    p.add_argument("--sync-uri")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with memory_monitor(args.output_dir):
        print(json.dumps(train(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
