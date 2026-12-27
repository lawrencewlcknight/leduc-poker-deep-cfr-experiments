"""Experiment 37 uses the original Experiment 33 source archive and per-seed clocks."""
import hashlib
import json
from pathlib import Path

from gcp.deep_cfr_selected_36h_batch import DEFAULT_PROJECT, DEFAULT_REGION, SEEDS

EXPERIMENT_ID = 37
PARENT_RUN_ID = "exp33-compact36h-160c51c-r1"
BUCKET = f"gs://{DEFAULT_PROJECT}-leduc-poker-results"
BUCKET_LOCATION = "europe-west1"
BOOT_IMAGE = "projects/batch-custom-image/global/images/batch-debian-12-official-20261130-00-p01"
ADDITIONAL_HOURS = 24
MAX_WALL_HOURS = 36
MILESTONES = (36, 42, 48, 54, 60)
MANIFEST = Path(__file__).with_name("parent_manifest.json")
LOCK = Path(__file__).with_name("environment_requirements.txt")


def validate_object(obj, path):
    uri, sep, generation = obj["uri"].partition("#")
    if (uri != path or not sep or not generation.isdigit()
            or obj["size"] <= 0 or not obj["md5_base64"]):
        raise ValueError(f"Expected an exact object generation and checksum for {path}")


def parent_manifest():
    manifest = json.loads(MANIFEST.read_text())
    root = f"{BUCKET}/{PARENT_RUN_ID}"
    if (manifest["parent_experiment_id"] != 33 or manifest["parent_run_id"] != PARENT_RUN_ID
            or manifest["parent_uri"] != f"{root}/train"
            or set(manifest["seeds"]) != set(map(str, SEEDS))):
        raise ValueError("Expected all five completed compact Experiment 33 runs")
    validate_object(manifest["source"], f"{root}/source/source.tar.gz")
    lock_hash = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    for seed, record in manifest["seeds"].items():
        validate_object(record["checkpoint"], f"{root}/train/seed_{seed}/checkpoints/latest.pt")
        hashes, end = record["metadata_sha256"], record["endpoint"]
        if (hashes["environment_requirements.txt"] != lock_hash
                or hashes["checkpoints/latest.json"] != hashes["training_summary.json"]
                or not 36 <= end["training_hours"] < 37 or end["iteration"] % 50):
            raise ValueError(f"Invalid parent configuration or endpoint for seed {seed}")
    return manifest


def contract(run_id):
    manifest = parent_manifest()
    return {
        "experiment_id": EXPERIMENT_ID, "run_id": run_id,
        "parent_run_id": PARENT_RUN_ID, "source_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "project": DEFAULT_PROJECT, "region": DEFAULT_REGION, "machine_type": "n2-standard-4",
        "boot_image": BOOT_IMAGE, "torch_threads": 4, "seeds": list(SEEDS),
        "output_uri": f"{BUCKET}/{run_id}/train", "bucket_location": BUCKET_LOCATION,
        "clock": "Solver time including scheduled policy fitting and diagnostics",
        "additional_solver_hours": ADDITIONAL_HOURS, "reporting_hours": list(MILESTONES),
        "target_hours_by_seed": {
            seed: record["endpoint"]["training_hours"] + ADDITIONAL_HOURS
            for seed, record in manifest["seeds"].items()
        },
    }
