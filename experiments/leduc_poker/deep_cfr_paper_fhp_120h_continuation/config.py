"""Experiment 38 budgets start at the saved Experiment 36 endpoints."""
import hashlib
import json
from pathlib import Path

from experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation import config as previous

parent = previous.parent  # Original learner, dependency lock and Batch hardware.
EXPERIMENT_ID = 38
PARENT_RUN_ID = "exp36-paper-fhp96h-20261227-225651"
SEEDS = previous.SEEDS
ADDITIONAL_HOURS = 24
TRAINING_HOURS = 120  # Common comparison milestone, independent of the stop rule.
REPORTING_HOURS = (*previous.REPORTING_HOURS, 102, 108, 114, 120)
MAX_WALL_HOURS = 72
BUCKET_LOCATION = "europe-west1"
MANIFEST_PATH = Path(__file__).with_name("parent_manifest.json")


def parent_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text())
    if (manifest["parent_run_id"] != PARENT_RUN_ID
            or manifest["parent_experiment_id"] != previous.EXPERIMENT_ID
            or manifest["parent_uri"] != f"{parent.BUCKET_ROOT}/{PARENT_RUN_ID}"
            or set(manifest["seeds"]) != set(map(str, SEEDS))):
        raise ValueError("Expected the five completed Experiment 36 seeds")
    prior = previous.cohort_metadata()
    for seed, record in manifest["seeds"].items():
        checkpoint, endpoint = record["checkpoint"], record["endpoint"]
        uri = f"{manifest['parent_uri']}/seed_{seed}/checkpoints/latest.pt"
        if (not checkpoint["generation"].isdigit() or not checkpoint["md5_base64"]
                or checkpoint["uri"] != f"{uri}#{checkpoint['generation']}"
                or checkpoint["size"] <= 0):
            raise ValueError(f"Missing pinned full checkpoint for seed {seed}")
        hashes = record["metadata_sha256"]
        requested = prior["target_hours_by_seed"][seed]
        if (endpoint["requested_training_hours"] != requested
                or not requested * 3600 <= endpoint["active_training_seconds"] < 97 * 3600
                or endpoint["resume_count"] != 2
                or hashes["environment_requirements.txt"] != parent.REFERENCE_ENVIRONMENT_SHA256
                or hashes["parent_manifest.json"] != prior["source_manifest_sha256"]):
            raise ValueError(f"Unexpected Experiment 36 endpoint for seed {seed}")
    return manifest


def target_hours(endpoint):
    return (endpoint["active_training_seconds"] + ADDITIONAL_HOURS * 3600) / 3600


def cohort_metadata():
    manifest = parent_manifest()
    reference = previous.cohort_metadata()
    reference.update(
        experiment_id=EXPERIMENT_ID, parent_experiment_id=previous.EXPERIMENT_ID,
        parent_run_id=PARENT_RUN_ID, parent_uri=manifest["parent_uri"],
        parent_training_hours=previous.TRAINING_HOURS, additional_active_hours=ADDITIONAL_HOURS,
        target_hours_by_seed={s: target_hours(r["endpoint"]) for s, r in manifest["seeds"].items()},
        source_manifest_sha256=hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        reporting_hours=list(REPORTING_HOURS), max_wall_hours=MAX_WALL_HOURS,
        output_bucket_location=BUCKET_LOCATION,
    )
    return reference
