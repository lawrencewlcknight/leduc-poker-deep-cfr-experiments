"""Continuation contract; the original learner and runtime remain unchanged."""
import hashlib
import json
from pathlib import Path

from experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds import config as parent

EXPERIMENT_ID = 35
PARENT_RUN_ID = "exp34-paper-fhp-five-seeds-20261212-010452"
SEEDS = parent.SEEDS
TRAINING_HOURS = 72.0
MAX_WALL_HOURS = 96
MANIFEST_PATH = Path(__file__).with_name("parent_manifest.json")


def parent_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text())
    if (manifest["parent_run_id"] != PARENT_RUN_ID
            or manifest["parent_experiment_id"] != 34
            or manifest["parent_uri"] != f"{parent.BUCKET_ROOT}/{PARENT_RUN_ID}"
            or set(manifest["seeds"]) != {str(s) for s in SEEDS}):
        raise ValueError("Expected the completed Experiment 34 five-seed cohort")
    for seed, record in manifest["seeds"].items():
        checkpoint = record["checkpoint"]
        expected_uri = (f"{manifest['parent_uri']}/seed_{seed}/checkpoints/latest.pt"
                        f"#{checkpoint['generation']}")
        if checkpoint["uri"] != expected_uri or checkpoint["size"] <= 0:
            raise ValueError("Parent checkpoint must be pinned to an exact source generation")
        if not 36*3600 <= record["endpoint"]["active_training_seconds"] < 72*3600:
            raise ValueError("Parent state must be the completed 36-hour endpoint")
    return manifest


def cohort_metadata():
    reference = parent.cohort_metadata()
    reference.update(
        experiment_id=EXPERIMENT_ID, cohort_version=1, parent_experiment_id=34,
        parent_run_id=PARENT_RUN_ID, parent_uri=f"{parent.BUCKET_ROOT}/{PARENT_RUN_ID}",
        training_hours=TRAINING_HOURS, reuse_original_seed=False,
        continuation_from_full_checkpoint=True, fresh_training=False,
        source_manifest_sha256=hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        clock_definition="Cumulative traversal plus advantage fitting; policy fitting and evaluation excluded",
        reporting_hours=[36, 48, 60, 72], max_wall_hours=MAX_WALL_HOURS,
    )
    return reference
