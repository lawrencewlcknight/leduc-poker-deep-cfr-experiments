"""Standalone worker checks and reporting, executed outside the pinned learner.

The bootstrap copies this file beside reference_runtime.py. Importing this
module does not load PyTorch or contact cloud storage.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.digest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def training_target(cohort, seed):
    if "target_hours_by_seed" in cohort:
        return cohort["target_hours_by_seed"][str(seed)]
    return cohort["training_hours"]


def claim_for(cohort, seed, run_id):
    return {"experiment_id": cohort["experiment_id"], "cohort_version": cohort["cohort_version"],
            "run_id": run_id, "seed": seed, "parent_run_id": cohort["parent_run_id"],
            "original_commit": cohort["original_commit"],
            "machine_type": cohort["machine_type"],
            "torch_num_threads": cohort["torch_num_threads"],
            "training_hours": training_target(cohort, seed),
            "source_manifest_sha256": cohort["source_manifest_sha256"]}


def validate_state(payload, seed, cohort, endpoint, *, fresh):
    if payload.get("type") != "deep_cfr_paper_fhp_training_state" or payload.get("version") != 1:
        raise ValueError("Not a full reference-learner checkpoint")
    state, solver = payload["run"], payload["solver"]
    if state["seed"] != seed or state["smoke"]:
        raise ValueError("Parent seed mismatch or smoke checkpoint")
    if (state["training_config"]["torch_num_threads"] != cohort["torch_num_threads"]
            or state["sessions"][-1]["device"] != "cpu"
            or state["provenance"]["git_commit"] != cohort["original_commit"]
            or state["provenance"]["source_sha256"] != cohort["source_sha256"]):
        raise ValueError("Checkpoint runtime, threads or source identity differs from the reference")
    # From Experiment 36 onwards each saved learner has its own stop budget.
    parent_hours = endpoint.get("requested_training_hours", cohort.get("parent_training_hours", 36))
    parent_resumes = endpoint.get("resume_count", 0)
    target = training_target(cohort, seed)
    if "additional_active_hours" in cohort:
        required = endpoint["active_training_seconds"] + cohort["additional_active_hours"] * 3600
        if not math.isclose(target * 3600, required, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Cumulative target does not give this seed its full extension")
    if state["requested_training_hours"] not in (parent_hours, target):
        raise ValueError("Unexpected parent or continuation training budget")
    if not endpoint["active_training_seconds"] <= state["active_training_seconds"] < target*3600:
        raise ValueError(f"Checkpoint predates the parent endpoint or has already reached {target} hours")
    if not state["metrics"]:
        raise ValueError("Missing parent evaluation history")
    if fresh or state["requested_training_hours"] == parent_hours:
        if state["resume_count"] != parent_resumes or state["requested_training_hours"] != parent_hours:
            raise ValueError("Initial continuation must start from the matching completed parent")
        for key in ("active_training_seconds", "policy_fitting_seconds"):
            if not math.isclose(state[key], endpoint[key], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Parent checkpoint endpoint mismatch: {key}")
        for key, state_key in (("iteration", "completed_iterations"), ("nodes_touched", "nodes_touched")):
            if solver[state_key] != endpoint[key]:
                raise ValueError(f"Parent checkpoint endpoint mismatch: {key}")
        if not math.isclose(state["metrics"][-1]["exploitability"], endpoint["exploitability"], abs_tol=1e-12):
            raise ValueError("Parent policy metric does not match the analysed endpoint")
    elif state["resume_count"] <= parent_resumes:
        raise ValueError("Saved continuation lacks a resume from the parent")


def prepare(output, seed, run_id, cohort, manifest, *, resume=False):
    """Validate a downloaded parent/fork before any learner update or cloud claim."""
    import torch

    output = Path(output)
    record = manifest["seeds"][str(seed)]
    expected_claim = claim_for(cohort, seed, run_id)
    checkpoint = output / "checkpoints/latest.pt"
    if resume:
        if (read_json(output / "cloud_run_claim.json") != expected_claim
                or read_json(output / "cohort.json") != cohort):
            raise ValueError("Recovery requires the same continuation cohort, run, seed and hardware")
    else:
        for relative, expected in record["metadata_sha256"].items():
            if digest(output / relative).hex() != expected:
                raise ValueError(f"Parent metadata changed: {relative}")
        parent = read_json(output / "analysis/training_summary.json")
        if parent["status"] != "complete" or parent["seed"] != seed:
            raise ValueError("Parent run is incomplete or belongs to another seed")
        if (checkpoint.stat().st_size != record["checkpoint"]["size"]
                or base64.b64encode(digest(checkpoint, "md5")).decode() != record["checkpoint"]["md5_base64"]):
            raise ValueError("Parent checkpoint checksum or size mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    validate_state(payload, seed, cohort, record["endpoint"], fresh=not resume)
    metadata = read_json(output / "experiment_metadata.json")
    if (payload["run"]["training_config"] != metadata["training_config"]
            or payload["run"]["recording_config"] != metadata["recording_config"]):
        raise ValueError("Checkpoint configuration does not match recorded metadata")
    imported = {"iteration": payload["solver"]["completed_iterations"],
                "nodes_touched": payload["solver"]["nodes_touched"],
                "active_training_seconds": payload["run"]["active_training_seconds"]}
    del payload  # Release the full checkpoint before the original trainer loads it.
    if not resume:
        # Nest the preceding stage's own archive before saving its metadata.
        archive = output / "parent_reference"
        if archive.is_dir():
            previous = archive.rename(output / "previous_reference")
            archive.mkdir()
            previous.rename(archive / "parent_reference")
        for relative in set(record["metadata_sha256"]) | {"resource_usage.txt"}:
            if relative.startswith("parent_reference/"):
                continue  # Already nested above.
            source = output / relative
            if source.exists():
                destination = archive / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if relative in ("analysis/continuation_summary.json", "analysis/training_summary.json"):
                    source.rename(destination)  # Do not publish stale completion records.
                else:
                    shutil.copy2(source, destination)
        # A hard link preserves the imported state when latest.pt is replaced atomically.
        parent_hours = cohort.get("parent_training_hours", 36)
        os.link(checkpoint, output / f"checkpoints/end_{parent_hours:g}h.pt")
        write_json(output / "continuation_origin.json", {
            "parent_uri": f"{manifest['parent_uri']}/seed_{seed}",
            "parent_checkpoint": record["checkpoint"], "parent_endpoint": record["endpoint"],
            "target_training_hours": expected_claim["training_hours"], "imported_state": imported})
    write_json(output / "cohort.json", cohort)
    write_json(output / "cloud_run_claim.json", expected_claim)
    write_json(output / "continuation_preflight.json", {
        "verified": True, "resume_continuation": resume, "imported_state": imported,
        "source_manifest_sha256": cohort["source_manifest_sha256"]})


def read_curve(path, seed):
    with path.open() as stream:
        raw = list(csv.DictReader(stream))
    rows = [{key: float(row[key]) for key in
             ("iteration", "nodes_touched", "training_hours", "exploitability", "nash_conv")}
            for row in raw]
    if not rows or any(int(row["seed"]) != seed for row in raw):
        raise ValueError("Missing or mixed-seed checkpoint history")
    for row in rows:
        if (not all(math.isfinite(value) for value in row.values())
                or not math.isclose(row["nash_conv"], 2*row["exploitability"], abs_tol=1e-12)):
            raise ValueError("Invalid exact evaluation record")
    if any(a["iteration"] >= b["iteration"] or a["training_hours"] >= b["training_hours"]
           or a["nodes_touched"] >= b["nodes_touched"]
           for a, b in zip(rows, rows[1:])):
        raise ValueError("Checkpoint history must increase without duplicates")
    return rows


def report(output, seed, manifest):
    """Summarise actual threshold crossings without changing the original recorder."""
    output = Path(output)
    summary = read_json(output / "analysis/training_summary.json")
    parent = manifest["seeds"][str(seed)]["endpoint"]
    # Experiment 35 used a fixed 72-hour target and its original reporting grid.
    experiment, parent_hours, target, hours = 35, 36, 72, (36, 48, 60, 66, 72)
    rows = read_curve(output / "checkpoint_curves.csv", seed)
    original = None
    parent_id = manifest["parent_experiment_id"]
    if parent_id in (35, 36):
        cohort = read_json(output / "cohort.json")
        claim = read_json(output / "cloud_run_claim.json")
        if (cohort["experiment_id"] != {35: 36, 36: 38}[parent_id]
                or cohort["parent_experiment_id"] != parent_id
                or cohort["parent_run_id"] != manifest["parent_run_id"]
                or claim != claim_for(cohort, seed, claim["run_id"])):
            raise ValueError("Wrong continuation identity")
        experiment, parent_hours = cohort["experiment_id"], cohort["parent_training_hours"]
        target, hours = training_target(cohort, seed), cohort["reporting_hours"]
        history = output / "parent_reference/checkpoint_curves.csv"
        if digest(history).hex() != manifest["seeds"][str(seed)]["metadata_sha256"]["checkpoint_curves.csv"]:
            raise ValueError("Archived parent curve changed")
        original = read_curve(history, seed)
        if rows[:len(original)] != original:
            raise ValueError("The continuation changed the parent evaluation history")
        if (any(rows[-1][k] != summary[k] for k in rows[-1])
                or not math.isclose(summary["training_hours"] * 3600, summary["active_training_seconds"])
                or summary["active_training_seconds"] < parent["active_training_seconds"]
                + cohort["additional_active_hours"] * 3600):
            raise ValueError("Endpoint must cover the full extension and match the last recorded policy")
    if (summary["status"] != "complete" or summary["smoke"] or summary["seed"] != seed
            or summary["requested_training_hours"] != target or summary["training_hours"] < target
            or summary["resume_count"] <= parent.get("resume_count", 0)):
        raise ValueError("Continuation did not complete its cumulative active training budget")
    if not math.isclose(rows[-1]["exploitability"], summary["exploitability"], abs_tol=1e-12):
        raise ValueError("Endpoint does not match the final policy")
    milestones = {str(h): next(row for row in rows if row["training_hours"] >= h) for h in hours}
    # A seed may have crossed the nominal milestone before completing its budget.
    initial = original[-1] if original else milestones[str(parent_hours)]
    if (initial["iteration"] != parent["iteration"]
            or (original and (initial["nodes_touched"] != parent["nodes_touched"]
                              or not math.isclose(initial["training_hours"] * 3600,
                                                  parent["active_training_seconds"], abs_tol=1e-6)))
            or not math.isclose(initial["exploitability"], parent["exploitability"], abs_tol=1e-12)):
        raise ValueError(f"The original {parent_hours}-hour policy was not retained")
    result = {"experiment_id": experiment, "seed": seed, "status": "complete",
              "parent_run_id": manifest["parent_run_id"], "milestones": milestones,
              "endpoint": summary,
              "additional_active_hours": (summary["active_training_seconds"]-parent["active_training_seconds"])/3600,
              "additional_policy_fitting_hours": (summary["policy_fitting_seconds"]-parent["policy_fitting_seconds"])/3600,
              "metric": "Exact NashConv/2 in native Leduc ante units",
              "selection": "First checkpoint crossing each threshold; final scheduled policy is primary"}
    if original:
        result["run_id"] = claim["run_id"]
        result["source_manifest_sha256"] = cohort["source_manifest_sha256"]
    if experiment == 38:
        result["parent_endpoint"] = initial
    write_json(output / "analysis/continuation_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("checkpoint-uri", "prepare", "report"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    if str(args.seed) not in manifest["seeds"]:
        parser.error("Seed is not in the completed parent cohort")
    if args.action == "checkpoint-uri":
        print(manifest["seeds"][str(args.seed)]["checkpoint"]["uri"])
    elif args.action == "prepare":
        from reference_runtime import verify_reference

        cohort = read_json(args.cohort)
        if digest(args.manifest).hex() != cohort["source_manifest_sha256"]:
            raise ValueError("Source manifest identity changed")
        verification = verify_reference(args.repository, args.lock, cohort)
        prepare(args.output, args.seed, args.run_id, cohort, manifest, resume=args.resume)
        write_json(args.output / "reference_verification.json", verification)
    else:
        report(args.output, args.seed, manifest)


if __name__ == "__main__":
    main()
