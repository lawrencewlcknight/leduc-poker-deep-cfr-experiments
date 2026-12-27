"""Five pinned Experiment 35 endpoints and their additional active-time budgets."""
import hashlib
import json
from pathlib import Path

from experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds import config as parent

EXPERIMENT_ID = 36
PARENT_RUN_ID = "exp35-paper-fhp72h-20261215-002036"
SEEDS = parent.SEEDS
ADDITIONAL_HOURS = 24
TRAINING_HOURS = 96  # Shared comparison milestone. Each actual stop is parent + 24.
MAX_WALL_HOURS = 72
REPORTING_HOURS = (36, 72, 78, 84, 90, 96)
BUCKET_LOCATION = "europe-west1"
MANIFEST_PATH = Path(__file__).with_name("parent_manifest.json")


def parent_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text())
    if (manifest["parent_run_id"] != PARENT_RUN_ID
            or manifest["parent_experiment_id"] != 35
            or manifest["parent_uri"] != f"{parent.BUCKET_ROOT}/{PARENT_RUN_ID}"
            or set(manifest["seeds"]) != set(map(str, SEEDS))):
        raise ValueError("Expected all five seeds from the completed Experiment 35 run")
    for seed, record in manifest["seeds"].items():
        checkpoint, endpoint = record["checkpoint"], record["endpoint"]
        uri = f"{manifest['parent_uri']}/seed_{seed}/checkpoints/latest.pt"
        if (not checkpoint["generation"].isdigit() or not checkpoint["md5_base64"]
                or checkpoint["uri"] != f"{uri}#{checkpoint['generation']}"
                or checkpoint["size"] <= 0):
            raise ValueError(f"Missing pinned full checkpoint for seed {seed}")
        if (not 72 * 3600 <= endpoint["active_training_seconds"] < 73 * 3600
                or endpoint["resume_count"] != 1
                or record["metadata_sha256"]["environment_requirements.txt"]
                != parent.REFERENCE_ENVIRONMENT_SHA256):
            raise ValueError(f"Unexpected Experiment 35 endpoint for seed {seed}")
    return manifest


def target_hours(endpoint):
    return (endpoint["active_training_seconds"] + ADDITIONAL_HOURS * 3600) / 3600


def cohort_metadata():
    manifest = parent_manifest()
    reference = parent.cohort_metadata()
    reference.update(
        experiment_id=EXPERIMENT_ID, cohort_version=1, parent_experiment_id=35,
        parent_run_id=PARENT_RUN_ID, parent_uri=manifest["parent_uri"],
        parent_training_hours=72, additional_active_hours=ADDITIONAL_HOURS,
        target_hours_by_seed={s: target_hours(r["endpoint"]) for s, r in manifest["seeds"].items()},
        continuation_from_full_checkpoint=True, fresh_training=False,
        source_manifest_sha256=hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        clock_definition="Cumulative traversal plus advantage fitting only",
        reporting_hours=list(REPORTING_HOURS), max_wall_hours=MAX_WALL_HOURS,
        output_bucket=parent.BUCKET_ROOT, output_bucket_location=BUCKET_LOCATION,
    )
    # The original replication has a single scalar budget. This stage has five.
    del reference["training_hours"]
    return reference
