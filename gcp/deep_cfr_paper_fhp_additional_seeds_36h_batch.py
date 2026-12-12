#!/usr/bin/env python3
"""Generate Experiment 34's four parallel seed tasks; never submit a cloud job."""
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

from experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds import config
from gcp.deep_cfr_paper_fhp_36h_batch import parse_seeds


def build_job(args):
    seeds = args.seeds
    if seeds is None:
        seeds = config.ADDITIONAL_SEEDS[:1] if args.kind == "smoke" else config.ADDITIONAL_SEEDS
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(seed not in config.ADDITIONAL_SEEDS for seed in seeds)):
        raise ValueError("Use only additional seeds 2025,31415,27182,16180; exclude completed seed 1234")
    if not re.fullmatch(r"exp34-[a-z0-9-]+", args.run_id):
        raise ValueError("Use a new run-id starting with exp34- and containing lowercase letters/digits/hyphens")
    if args.kind not in {"train", "smoke"} or (args.kind == "smoke" and args.resume):
        raise ValueError("Use train or smoke; smoke runs cannot resume")
    lock = config.REFERENCE_ENVIRONMENT_PATH.read_bytes()
    if hashlib.sha256(lock).hexdigest() != config.REFERENCE_ENVIRONMENT_SHA256:
        raise ValueError("Vendored original dependency lock has changed")
    verifier = Path(config.__file__).with_name("verify_reference.py").read_text()
    cohort = json.dumps(config.cohort_metadata(), indent=2)
    q = shlex.quote
    flags = " --smoke" if args.kind == "smoke" else " --resume" if args.resume else ""
    hours = 0.00001 if args.kind == "smoke" else config.TRAINING_HOURS
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/exp34-matplotlib PIP_CACHE_DIR=/tmp/exp34-pip-cache
SEEDS=({' '.join(map(str, seeds))})
TASK_INDEX="${{BATCH_TASK_INDEX:-0}}"
if [[ ! "$TASK_INDEX" =~ ^[0-9]+$ ]] || (( TASK_INDEX >= ${{#SEEDS[@]}} )); then
  echo "Invalid Batch task index: $TASK_INDEX" >&2
  exit 2
fi
SOURCE_SEED="${{SEEDS[$TASK_INDEX]}}"
RUN_ID={q(args.run_id)}
WORK_ROOT="/workspace/exp34-$TASK_INDEX-${{BATCH_TASK_RETRY_ATTEMPT:-0}}"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_DIR="$WORK_ROOT/output"
REMOTE_TASK={q(config.BUCKET_ROOT)}/$RUN_ID/seed_$SOURCE_SEED
mkdir -p "$WORK_ROOT" "$MPLCONFIGDIR" "$PIP_CACHE_DIR"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git ca-certificates python3-pip python3-dev python3-venv
git clone --filter=blob:none --no-checkout {q(config.REPO_URL)} "$REPOSITORY"
git -C "$REPOSITORY" checkout --detach {q(config.ORIGINAL_COMMIT)}
test "$(git -C "$REPOSITORY" rev-parse HEAD)" = {q(config.ORIGINAL_COMMIT)}
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
cd "$REPOSITORY"
if [[ {int(args.resume)} = 1 ]]; then
  gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"
  test -f "$OUTPUT_DIR/checkpoints/latest.pt"
  test -s "$OUTPUT_DIR/cloud_run_claim.json"
else
  mkdir -p "$OUTPUT_DIR"
fi
cat > "$OUTPUT_DIR/reference_environment_requirements.txt" <<'EXP34_LOCK'
{lock.decode().rstrip()}
EXP34_LOCK
cat > "$OUTPUT_DIR/cohort.json" <<'EXP34_COHORT'
{cohort}
EXP34_COHORT
cat > "$WORK_ROOT/verify_reference.py" <<'EXP34_VERIFY'
{verifier.rstrip()}
EXP34_VERIFY
# No unpinned runtime install: use every package version from seed 1234.
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation \\
  --extra-index-url https://download.pytorch.org/whl/cpu \\
  -r "$OUTPUT_DIR/reference_environment_requirements.txt"
python -m pip install --no-cache-dir --no-build-isolation --no-deps -e "$REPOSITORY"
python -m pip check
python "$WORK_ROOT/verify_reference.py" "$REPOSITORY" "$OUTPUT_DIR" \\
  "$SOURCE_SEED" "$RUN_ID" {q(args.kind)} {int(args.resume)}
if [[ {int(args.resume)} = 0 ]]; then
  gcloud storage cp --if-generation-match=0 \\
    "$OUTPUT_DIR/cloud_run_claim.json" "$REMOTE_TASK/cloud_run_claim.json"
fi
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
python -m {config.TRAINING_MODULE} train \\
  --output-dir "$OUTPUT_DIR" --seed "$SOURCE_SEED" \\
  --training-hours {hours} --device cpu --torch-num-threads 8 \\
  --sync-uri "$REMOTE_TASK"{flags}
'''
    return {
        "taskGroups": [{"taskCount": len(seeds), "parallelism": len(seeds),
            "taskCountPerNode": 1, "taskSpec": {
                "runnables": [{"script": {"text": script}}],
                "computeResource": {"cpuMilli": 8000, "memoryMib": 60000},
                "maxRetryCount": 0,
                "maxRunDuration": "7200s" if args.kind == "smoke" else "345600s",
            }}],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"regions/{config.REGION}"]},
            "serviceAccount": {"email": config.SERVICE_ACCOUNT},
            "instances": [{"policy": {
                "machineType": "n2-highmem-8", "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 200, "type": "pd-balanced", "image": config.BOOT_IMAGE},
            }}],
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "deep-cfr-exp34-seeds", "parent": "deep-cfr-exp31",
                   "stage": args.kind},
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("train", "smoke"), default="train")
    parser.add_argument("--seeds", type=parse_seeds, default=None,
                        help="All four missing seeds by default; seed 2025 for smoke. Subsets allow recovery.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue selected extension seeds under their existing run-id to 36 cumulative hours")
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
    print(f"Wrote {args.output}; no job has been submitted.")


if __name__ == "__main__":
    main()
