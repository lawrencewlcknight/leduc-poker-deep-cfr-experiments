"""Standalone Experiment 37 checks and reporting, outside the archived source tree."""
import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()


def verify_runtime(lock):
    if platform.python_version() != "3.11.2":
        raise ValueError("Experiment 33 requires Python 3.11.2")
    for line in lock.read_text().splitlines():
        package, version = line.split("==")
        if importlib.metadata.version(package) != version:
            raise ValueError(f"Experiment 33 requires {line}")


def verify_state(payload, seed, metadata, endpoint, target, *, recovery):
    if (payload.get("format") != "deep_cfr_selected_36h_v1"
            or payload["provenance"] != metadata["provenance"]
            or json.loads(json.dumps(payload["config"])) != metadata["config"]):
        raise ValueError("Expected the original Experiment 33 full learner and runtime")
    state, solver = payload["run_state"], payload["solver"]
    iteration = solver["iteration"] - 1
    hours = state["training_seconds"] / 3600
    counters = solver["training_state"]
    buffers = [solver["strategy_buffer"], *solver["advantage_buffers"]]
    if (state["seed"] != seed or iteration != state["completed_blocks"] * 50
            or iteration < endpoint["iteration"] or counters["iterations_since_policy_train"] != 0
            or counters["policy_training_events"] != iteration // 10
            or len(buffers) != 3 or any(not b["compact"] or b["size"] != 5_000_000
                                        or b["capacity"] != b["size"] or b["add_calls"] < b["size"]
                                        for b in buffers)
            or not {"numpy", "python", "torch"} <= solver["rng_state"].keys()
            or not solver["policy_opt_state_dict"] or len(solver["advantage_opt_state_dicts"]) != 2):
        raise ValueError("Invalid seed, schedule, replay, optimiser or random state")
    if not endpoint["training_hours"] <= hours < target:
        raise ValueError("Checkpoint predates the parent or has already reached its target")
    if not recovery or state["resume_count"] == 0:
        if (state["resume_count"] != 0 or hours != endpoint["training_hours"]
                or iteration != endpoint["iteration"] or counters["nodes_touched"] != endpoint["nodes_touched"]
                or state["rows"][-1]["exploitability"] != endpoint["exploitability"]):
            raise ValueError("Initial checkpoint differs from the completed 36-hour endpoint")
    return {"iteration": iteration, "training_hours": hours, "resume_count": state["resume_count"]}


def prepare(out, seed, manifest, contract, *, recovery=False):
    """Check the import in its own process, then let the original trainer restore it."""
    import torch

    record = manifest["seeds"][str(seed)]
    endpoint = record["endpoint"]
    target = contract["target_hours_by_seed"][str(seed)]
    if target != endpoint["training_hours"] + 24:
        raise ValueError("Each seed needs 24 more solver hours from its actual endpoint")
    checkpoint = out / "checkpoints/latest.pt"
    claim = {"experiment_id": 37, "run_id": contract["run_id"], "seed": seed,
             "parent_run_id": manifest["parent_run_id"], "parent_checkpoint": record["checkpoint"],
             "target_training_hours": target, "source_manifest_sha256": contract["source_manifest_sha256"]}
    archive = out / "parent_reference"
    if recovery:
        if read(out / "cloud_run_claim.json") != claim or read(out / "continuation.json") != contract:
            raise ValueError("Recovery requires the same Experiment 37 run and seed")
    else:
        obj = record["checkpoint"]
        if (checkpoint.stat().st_size != obj["size"]
                or base64.b64encode(digest(checkpoint, "md5")).decode() != obj["md5_base64"]):
            raise ValueError("Parent checkpoint size or checksum mismatch")
    parent = archive if recovery else out
    for name, sha in record["metadata_sha256"].items():
        if digest(parent / name).hex() != sha:
            raise ValueError(f"Parent file changed: {name}")
    metadata = read(parent / "experiment_metadata.json")
    summary = read(parent / "training_summary.json")
    if (any(r["status"] != "complete" or r["experiment_id"] != 33 or r["seed"] != seed
            or r["smoke"] or r["requested_training_hours"] != 36 for r in (metadata, summary))
            or summary["resume_count"] != 0 or any(summary[k] != v for k, v in endpoint.items())):
        raise ValueError("Parent must be the completed production run for this seed")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored = verify_state(payload, seed, metadata, endpoint, target, recovery=recovery)
    del payload
    if not recovery:
        for name in record["metadata_sha256"]:
            dest = archive / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Keep old completion flags and resource measurements out of the new session.
            if name in ("training_summary.json", "cloud_run_claim.txt", "memory_usage.jsonl", "resource_usage.txt"):
                (out / name).rename(dest)
            else:
                shutil.copy2(out / name, dest)
        write(out / "continuation.json", contract)
        write(out / "cloud_run_claim.json", claim)
    write(out / "continuation_preflight.json", {"verified": True, "recovery": recovery, **restored})


def report(out, seed, manifest, contract):
    record = manifest["seeds"][str(seed)]
    parent = record["endpoint"]
    summary = read(out / "training_summary.json")
    target = contract["target_hours_by_seed"][str(seed)]
    if (summary["experiment_id"] != 33 or summary["seed"] != seed or summary["smoke"]
            or summary["status"] != "complete" or summary["resume_count"] < 1
            or summary["requested_training_hours"] != target
            or not math.isfinite(summary["training_hours"]) or summary["training_hours"] < target
            or summary["buffer_sizes"] != [5_000_000] * 3
            or read(out / "checkpoints/latest.json") != summary
            or read(out / "continuation.json") != contract):
        raise ValueError("Missing or incomplete continuation endpoint")
    # The archived trainer regenerates the original CSV from the restored run state.
    path = out / "checkpoint_curves.csv"
    original = out / "parent_reference/checkpoint_curves.csv"
    if (digest(original).hex() != record["metadata_sha256"]["checkpoint_curves.csv"]
            or not path.read_bytes().startswith(original.read_bytes())):
        raise ValueError("Original Experiment 33 curve was not preserved")
    with path.open(newline="") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    fresh = []
    for i, row in enumerate(rows, 1):
        if (not all(math.isfinite(x) for x in row.values()) or row["seed"] != seed
                or row["iteration"] != i * 25 or row["policy_training_events"] != i * 25 // 10
                or row["iterations_since_policy_train"] != i * 25 % 10
                or row["nash_conv"] != 2 * row["exploitability"]
                or (i > 1 and any(row[k] <= rows[i-2][k] for k in ("nodes_touched", "training_hours")))):
            raise ValueError("Invalid evaluation, seed, checkpoint order or policy age")
        if row["iterations_since_policy_train"] == 0:
            fresh.append(row)
    if (not fresh or fresh[-1] != rows[-1] or fresh[-1]["training_hours"] > summary["training_hours"]
            or (len(fresh) > 1 and fresh[-2]["training_hours"] >= target)
            or any(fresh[-1][k] != summary[k] for k in ("iteration", "nodes_touched", "exploitability",
                                                       "average_policy_value", "policy_training_events"))):
        raise ValueError("Final policy differs from the completed block endpoint")
    # Diagnostic timestamps precede return from solve() by a few milliseconds.
    # Use the saved block clocks for the two known endpoints.
    start = next(r for r in fresh if r["iteration"] == parent["iteration"])
    if any(start[k] != parent[k] for k in ("nodes_touched", "exploitability", "policy_training_events")):
        raise ValueError("Wrong starting policy")
    start["training_hours"] = parent["training_hours"]
    fresh[-1]["training_hours"] = summary["training_hours"]
    milestones = {str(h): next(r for r in fresh if r["training_hours"] >= h)
                  for h in contract["reporting_hours"]}
    if milestones["36"] != start:
        raise ValueError("The 36-hour policy does not match the parent")
    result = {"experiment_id": 37, "seed": seed, "run_id": contract["run_id"], "status": "complete",
              "parent_run_id": manifest["parent_run_id"], "source_manifest_sha256": contract["source_manifest_sha256"],
              "milestones": milestones, "endpoint": summary,
              "additional_solver_hours": summary["training_hours"] - parent["training_hours"],
              "additional_nodes": summary["nodes_touched"] - parent["nodes_touched"],
              "change_36_to_final": summary["exploitability"] - parent["exploitability"]}
    write(out / "analysis/continuation_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    contract = read(root / "continuation.json")
    manifest = read(root / "parent_manifest.json")
    if (digest(root / "parent_manifest.json").hex() != contract["source_manifest_sha256"]
            or manifest["parent_run_id"] != contract["parent_run_id"]):
        raise ValueError("Wrong continuation manifest")
    if args.action == "prepare":
        verify_runtime(root / "environment_requirements.txt")
        prepare(args.output, args.seed, manifest, contract, recovery=args.recovery)
    else:
        report(args.output, args.seed, manifest, contract)


if __name__ == "__main__":
    main()
