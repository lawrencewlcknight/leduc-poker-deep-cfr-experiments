#!/usr/bin/env python3
"""Prepare Experiment 35's five parallel continuations; never submit a job."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds import verify_reference
from experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation import config
from gcp.deep_cfr_paper_fhp_36h_batch import parse_seeds


def build_job(args):
    parent = config.parent
    seeds = config.SEEDS if args.seeds is None else args.seeds
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in config.SEEDS for s in seeds):
        raise ValueError("Use unique seeds from the completed five-seed cohort")
    if not args.resume and set(seeds) != set(config.SEEDS):
        raise ValueError("Initial continuation requires all five seeds; subsets are for recovery")
    if not re.fullmatch(r"exp35-[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", args.run_id) or len(args.run_id) > 55:
        raise ValueError("Use a new exp35- run ID of at most 55 lowercase letters, digits and hyphens")
    config.parent_manifest()  # Reject unintended changes to the pinned parent cohort.
    lock = parent.REFERENCE_ENVIRONMENT_PATH.read_text()
    if hashlib.sha256(lock.encode()).hexdigest() != parent.REFERENCE_ENVIRONMENT_SHA256:
        raise ValueError("Original dependency lock changed")
    worker = Path(config.__file__).with_name("worker.py").read_text()
    reference = Path(verify_reference.__file__).read_text()
    cohort = json.dumps(config.cohort_metadata(), indent=2)
    manifest = config.MANIFEST_PATH.read_text().rstrip()
    q = shlex.quote
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/exp35-matplotlib PIP_CACHE_DIR=/tmp/exp35-pip-cache
SEEDS=({' '.join(map(str, seeds))})
TASK_INDEX="${{BATCH_TASK_INDEX:-0}}"
if [[ ! "$TASK_INDEX" =~ ^[0-9]+$ ]] || (( TASK_INDEX >= ${{#SEEDS[@]}} )); then
  echo "Invalid Batch task index: $TASK_INDEX" >&2
  exit 2
fi
SEED="${{SEEDS[$TASK_INDEX]}}"
RUN_ID={q(args.run_id)}
WORK_ROOT="/workspace/exp35-$TASK_INDEX-${{BATCH_TASK_RETRY_ATTEMPT:-0}}"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_DIR="$WORK_ROOT/output"
PARENT_SEED={q(parent.BUCKET_ROOT + '/' + config.PARENT_RUN_ID)}/seed_$SEED
REMOTE_TASK={q(parent.BUCKET_ROOT)}/$RUN_ID/seed_$SEED
mkdir -p "$WORK_ROOT" "$MPLCONFIGDIR" "$PIP_CACHE_DIR"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git ca-certificates python3-pip python3-dev python3-venv time
git clone --filter=blob:none --no-checkout {q(parent.REPO_URL)} "$REPOSITORY"
git -C "$REPOSITORY" checkout --detach {q(parent.ORIGINAL_COMMIT)}
test "$(git -C "$REPOSITORY" rev-parse HEAD)" = {q(parent.ORIGINAL_COMMIT)}
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
cd "$REPOSITORY"
cat > "$WORK_ROOT/worker.py" <<'EXP35_WORKER'
{worker.rstrip()}
EXP35_WORKER
cat > "$WORK_ROOT/reference_runtime.py" <<'EXP35_RUNTIME'
{reference.rstrip()}
EXP35_RUNTIME
cat > "$WORK_ROOT/cohort.json" <<'EXP35_COHORT'
{cohort}
EXP35_COHORT
cat > "$WORK_ROOT/parent_manifest.json" <<'EXP35_MANIFEST'
{manifest}
EXP35_MANIFEST
cat > "$WORK_ROOT/reference_environment_requirements.txt" <<'EXP35_LOCK'
{lock.rstrip()}
EXP35_LOCK
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation \\
  --extra-index-url https://download.pytorch.org/whl/cpu \\
  -r "$WORK_ROOT/reference_environment_requirements.txt"
python -m pip install --no-cache-dir --no-build-isolation --no-deps -e "$REPOSITORY"
python -m pip check
if [[ {int(args.resume)} = 1 ]]; then
  gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"
else
  mkdir -p "$OUTPUT_DIR/checkpoints"
  # Copy policy/metric history, then exactly one pinned full checkpoint.
  gcloud storage rsync --recursive --exclude='^checkpoints/' "$PARENT_SEED" "$OUTPUT_DIR"
  CHECKPOINT_URI=$(python "$WORK_ROOT/worker.py" checkpoint-uri \\
    --manifest "$WORK_ROOT/parent_manifest.json" --seed "$SEED")
  gcloud storage cp "$CHECKPOINT_URI" "$OUTPUT_DIR/checkpoints/latest.pt"
fi
python "$WORK_ROOT/worker.py" prepare --repository "$REPOSITORY" \\
  --lock "$WORK_ROOT/reference_environment_requirements.txt" \\
  --cohort "$WORK_ROOT/cohort.json" --manifest "$WORK_ROOT/parent_manifest.json" \\
  --output "$OUTPUT_DIR" --seed "$SEED" --run-id "$RUN_ID"{' --resume' if args.resume else ''}
if [[ {int(args.resume)} = 0 ]]; then
  gcloud storage cp --if-generation-match=0 \\
    "$OUTPUT_DIR/cloud_run_claim.json" "$REMOTE_TASK/cloud_run_claim.json"
fi
cp "$WORK_ROOT/parent_manifest.json" "$OUTPUT_DIR/parent_manifest.json"
cp "$WORK_ROOT/reference_environment_requirements.txt" "$OUTPUT_DIR/reference_environment_requirements.txt"
cp "$WORK_ROOT/worker.py" "$OUTPUT_DIR/continuation_worker.py"
python -m pip freeze --exclude-editable > "$OUTPUT_DIR/environment_requirements.txt"
publish_on_exit() {{
  training_exit=$?
  trap - EXIT
  set +e
  gcloud storage rsync --recursive --exclude='(^|/).*\\.(tmp|partial)(\\.[^/]*)?$' \\
    "$OUTPUT_DIR" "$REMOTE_TASK"
  upload_exit=$?
  if (( training_exit != 0 )); then exit "$training_exit"; fi
  exit "$upload_exit"
}}
trap publish_on_exit EXIT
# Start only by restoring the imported learner, never by initialising a fresh run.
/usr/bin/time -v -o "$OUTPUT_DIR/resource_usage.txt" \\
  python -m {parent.TRAINING_MODULE} train \\
  --output-dir "$OUTPUT_DIR" --seed "$SEED" --resume \\
  --training-hours {config.TRAINING_HOURS} --device cpu --torch-num-threads 4 \\
  --sync-uri "$REMOTE_TASK"
python "$WORK_ROOT/worker.py" report --manifest "$WORK_ROOT/parent_manifest.json" \\
  --output "$OUTPUT_DIR" --seed "$SEED"
'''
    return {
        "taskGroups": [{"taskCount": len(seeds), "parallelism": len(seeds),
                        "taskCountPerNode": 1, "taskSpec": {
                            "runnables": [{"script": {"text": script}}],
                            "computeResource": {"cpuMilli": 4000, "memoryMib": 16000},
                            "maxRetryCount": 0,
                            "maxRunDuration": f"{config.MAX_WALL_HOURS * 3600}s"}}],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"regions/{parent.REGION}"]},
            "serviceAccount": {"email": parent.SERVICE_ACCOUNT},
            "instances": [{"policy": {
                "machineType": parent.MACHINE_TYPE, "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 200, "type": "pd-balanced", "image": parent.BOOT_IMAGE}}}]},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "deep-cfr-exp35-72h", "parent": "deep-cfr-exp34", "stage": "train"},
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Recover this Experiment 35 run from its own latest checkpoints")
    parser.add_argument("--seeds", type=parse_seeds,
                        help="All five by default; subsets allowed only for recovery")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        job = build_job(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    count = job["taskGroups"][0]["taskCount"]
    print(f"Prepared Experiment 35: {args.output}; {count} seeds, 72-hour cumulative targets, no job submitted.")


if __name__ == "__main__":
    main()
