"""Replication only: no changes to Experiment 31's learner or recording protocol.

The cloud workers run the original committed trainer, not the current checkout.
Experiment 34 identifies the fresh five-seed batch; learner outputs retain ID 31.
"""
from pathlib import Path

EXPERIMENT_ID = 34
COHORT_VERSION = 2
SEEDS = (1234, 2025, 31415, 27182, 16180)
MACHINE_TYPE = "n2-standard-4"
TORCH_NUM_THREADS = 4
TRAINING_HOURS = 36.0
TRAINING_MODULE = "experiments.leduc_poker.deep_cfr_paper_fhp_36h.run"
ORIGINAL_RUN_ID = "exp31-paper-fhp-20261206-165153"
ORIGINAL_COMMIT = "e14d4e20bade24981d9569a0f685f568b1df878f"
REPO_URL = "https://github.com/lawrencewlcknight/leduc-poker-deep-cfr-experiments.git"
PROJECT = "praxis-citron-391817"
REGION = "us-central1"
BUCKET_ROOT = f"gs://{PROJECT}-leduc-poker-results"
SERVICE_ACCOUNT = f"leduc-experiment-runner@{PROJECT}.iam.gserviceaccount.com"
REFERENCE_ENVIRONMENT_URI = (
    f"{BUCKET_ROOT}/{ORIGINAL_RUN_ID}/seed_1234/environment_requirements.txt"
)
REFERENCE_ENVIRONMENT_SHA256 = "a3e72f4274f9a2e85bed378b28dc5fb3f30318ea216b60836abe71dda7b873e6"
REFERENCE_ENVIRONMENT_PATH = Path(__file__).with_name("reference_environment_requirements.txt")
PYTHON_VERSION = "3.11.2"
BOOT_IMAGE = "projects/batch-custom-image/global/images/batch-debian-12-official-20261130-00-p01"
SOURCE_SHA256 = {
    "experiments/leduc_poker/deep_cfr_paper_fhp_36h/run.py":
        "c567a7498620eae99d131f95c8b09fa7034cedbdb09e0d2a84676c50a16332bb",
    "experiments/leduc_poker/deep_cfr_paper_fhp_36h/config.py":
        "945aaac076c490bdbaa1d0963f474e110c1b632eb17ffdcbaa43ed1ada4d4818",
    "deep_cfr_poker/paper_fhp.py":
        "5b572db9f2b7ac56068bf07c71b80dec35aea4b78514edb931ac52957e82f7c2",
}


def cohort_metadata():
    return {
        "experiment_id": EXPERIMENT_ID,
        "cohort_version": COHORT_VERSION,
        "parent_experiment_id": 31,
        "original_run_id": ORIGINAL_RUN_ID,
        "original_seed_uri": f"{BUCKET_ROOT}/{ORIGINAL_RUN_ID}/seed_1234",
        "original_commit": ORIGINAL_COMMIT,
        "seeds": list(SEEDS),
        "reuse_original_seed": False,
        "machine_type": MACHINE_TYPE,
        "torch_num_threads": TORCH_NUM_THREADS,
        "training_hours": TRAINING_HOURS,
        "reference_environment_uri": REFERENCE_ENVIRONMENT_URI,
        "reference_environment_sha256": REFERENCE_ENVIRONMENT_SHA256,
        "source_sha256": SOURCE_SHA256,
        "python_version": PYTHON_VERSION,
        "boot_image": BOOT_IMAGE,
        "project": PROJECT,
        "region": REGION,
    }
