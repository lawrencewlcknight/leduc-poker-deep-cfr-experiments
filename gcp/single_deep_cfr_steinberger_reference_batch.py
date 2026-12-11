#!/usr/bin/env python3
"""Generate (but never submit) a Google Cloud Batch job for Experiment 32."""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
from pathlib import Path

REPO_URL = "https://github.com/lawrencewlcknight/leduc-poker-deep-cfr-experiments.git"
MODULE = "experiments.leduc_poker.single_deep_cfr_steinberger_reference.run"


def _q(value) -> str:
    return shlex.quote(str(value))


def parse_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("provide at least one seed, without duplicates")
    if any(seed < 0 or seed >= 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("seeds must lie between 0 and 2**32 - 1")
    return seeds


def validate_args(args) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.repo_ref):
        raise ValueError("--repo-ref must be a full 40-character commit SHA, not a branch")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        raise ValueError("--run-id must contain only letters, digits, underscores and hyphens")
    if not re.fullmatch(r"gs://[^/\s]+(?:/[^\s]*)?", args.bucket_root):
        raise ValueError("--bucket-root must be a gs:// bucket or prefix")
    if not args.service_account or not args.repo_url:
        raise ValueError("service account and repository URL must not be empty")
    if args.training_hours is None or not math.isfinite(args.training_hours) or args.training_hours <= 0:
        raise ValueError("--training-hours must be positive and finite")
    if not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0:
        raise ValueError("--max-wall-hours must be positive and finite")
    effective_hours = 0.00001 if args.kind == "smoke" else args.training_hours
    if args.max_wall_hours <= effective_hours:
        raise ValueError("wall-time limit must exceed active training hours")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("provide at least one distinct seed")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("seeds must lie between 0 and 2**32 - 1")
    if args.parallelism is not None and args.parallelism < 1:
        raise ValueError("--parallelism must be positive")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError("--max-iterations must be positive")
    if args.kind == "smoke" and args.resume:
        raise ValueError("smoke runs cannot resume production runs")


def _script(args) -> str:
    seeds = " ".join(str(seed) for seed in args.seeds)
    hours = 0.00001 if args.kind == "smoke" else args.training_hours
    max_iterations = args.max_iterations
    if args.kind == "smoke":
        max_iterations = 2 if max_iterations is None else min(2, max_iterations)
    flags = " --smoke" if args.kind == "smoke" else ""
    if args.resume:
        flags += " --resume"
    if max_iterations is not None:
        flags += f" --max-iterations {int(max_iterations)}"
    resume = "1" if args.resume else "0"
    # Synchronous uploads cannot race checkpoint replacement by a running writer.
    return f"""#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR=/tmp/exp32-matplotlib
export PIP_CACHE_DIR=/tmp/exp32-pip-cache
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO_URL={_q(args.repo_url)}
REPO_REF={_q(args.repo_ref.lower())}
BUCKET_ROOT={_q(args.bucket_root.rstrip('/'))}
RUN_ID={_q(args.run_id)}
SEEDS=({seeds})
TASK_INDEX="${{BATCH_TASK_INDEX:-0}}"
if [[ ! "$TASK_INDEX" =~ ^[0-9]+$ ]] || (( TASK_INDEX >= ${{#SEEDS[@]}} )); then
  echo "Invalid Batch task index: $TASK_INDEX" >&2
  exit 2
fi
SOURCE_SEED="${{SEEDS[$TASK_INDEX]}}"
WORK_ROOT="/workspace/exp32-$TASK_INDEX-${{BATCH_TASK_RETRY_ATTEMPT:-0}}"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_DIR="$WORK_ROOT/output"
VENV_ROOT="$WORK_ROOT/venv"
REMOTE_TASK="$BUCKET_ROOT/$RUN_ID/seed_$SOURCE_SEED"

if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git ca-certificates python3-pip python3-dev python3-venv
command -v gcloud >/dev/null
mkdir -p "$WORK_ROOT" "$MPLCONFIGDIR" "$PIP_CACHE_DIR"
git clone --filter=blob:none --no-checkout "$REPO_URL" "$REPOSITORY"
git -C "$REPOSITORY" checkout --detach "$REPO_REF"
test "$(git -C "$REPOSITORY" rev-parse HEAD)" = "$REPO_REF"
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$VENV_ROOT"
source "$VENV_ROOT/bin/activate"
cd "$REPOSITORY"

if [[ {_q(resume)} = 1 ]]; then
  mkdir -p "$OUTPUT_DIR"
  gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"
  test -f "$OUTPUT_DIR/checkpoints/latest.pt"
  test -s "$OUTPUT_DIR/environment_requirements.txt"
  python -m pip install --upgrade pip setuptools wheel
  # Install the recorded versions, including CPU-wheel local version suffixes.
  python -m pip install --no-cache-dir --no-build-isolation \\
    --extra-index-url https://download.pytorch.org/whl/cpu \\
    -r "$OUTPUT_DIR/environment_requirements.txt"
else
  # Atomic creation refuses a reused run/seed prefix, including concurrent jobs.
  python - "$SOURCE_SEED" "$REPO_REF" > "$WORK_ROOT/cloud_run_claim.json" <<'PY'
import json
import sys
print(json.dumps({{"seed": int(sys.argv[1]), "git_commit": sys.argv[2], "experiment": 32}}))
PY
  gcloud storage cp --if-generation-match=0 \\
    "$WORK_ROOT/cloud_run_claim.json" "$REMOTE_TASK/cloud_run_claim.json"
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \\
    "torch>=2.0,<3.0" "torchvision>=0.15,<1.0"
  python -m pip install --no-cache-dir --no-build-isolation -r "$REPOSITORY/requirements.txt"
fi
python -m pip install --no-cache-dir --no-build-isolation --no-deps -e "$REPOSITORY"
python -m pip check
mkdir -p "$OUTPUT_DIR"
# Omit the editable checkout's old VM path; its full SHA is pinned separately.
# This lock exists before the first checkpoint or cloud upload, even on failure.
python -m pip freeze --exclude-editable > "$OUTPUT_DIR/environment_requirements.txt"

publish_on_exit() {{
  training_exit=$?
  trap - EXIT
  set +e
  upload_exit=0
  if [[ -d "$OUTPUT_DIR" ]]; then
    gcloud storage rsync --recursive --exclude='(^|/).*\\.(tmp|partial)(\\.[^/]*)?$' \\
      "$OUTPUT_DIR" "$REMOTE_TASK"
    upload_exit=$?
  fi
  if (( training_exit != 0 )); then exit "$training_exit"; fi
  exit "$upload_exit"
}}
trap publish_on_exit EXIT

python -m {MODULE} train \\
  --output-dir "$OUTPUT_DIR" --seed "$SOURCE_SEED" \\
  --training-hours {_q(hours)} --device cpu --torch-num-threads 1 \\
  --sync-uri "$REMOTE_TASK"{flags}
"""


def build_job(args) -> dict:
    validate_args(args)
    count = len(args.seeds)
    parallelism = min(count, args.parallelism if args.parallelism is not None else count)
    return {
        "taskGroups": [{
            "taskSpec": {
                "runnables": [{"script": {"text": _script(args)}}],
                "computeResource": {"cpuMilli": 8000, "memoryMib": 30000},
                "maxRetryCount": 0,
                "maxRunDuration": f"{math.ceil(args.max_wall_hours * 3600)}s",
            },
            "taskCount": count,
            "parallelism": parallelism,
            "taskCountPerNode": 1,
        }],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"regions/{args.region}"]},
            "serviceAccount": {"email": args.service_account},
            "instances": [{"policy": {
                "machineType": "n2-standard-8",
                "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 200, "type": "pd-balanced"},
            }}],
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "sd-cfr-exp32-steinberger", "stage": args.kind},
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("train", "smoke"), default="train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-ref", required=True, help="Full committed and pushed 40-character SHA")
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--region", default="us-central1", help="Region for Batch VM placement")
    parser.add_argument("--bucket-root", required=True)
    parser.add_argument("--service-account", required=True)
    parser.add_argument("--seeds", type=parse_seeds, default=(1234, 2025, 31415, 27182, 16180))
    parser.add_argument("--parallelism", type=int, default=None)
    parser.add_argument("--training-hours", type=float, default=36.0,
                        help="Cumulative active training target per seed, including when resuming")
    parser.add_argument("--max-wall-hours", type=float, default=96.0,
                        help="Whole task timeout including installation, exact mixture evaluation and upload")
    parser.add_argument("--max-iterations", "--iterations", type=int, default=None,
                        dest="max_iterations",
                        help="Optional cumulative pilot iteration cap; stopping early does not complete the time budget")
    parser.add_argument("--resume", action="store_true",
                        help="Download and continue the same run-id/seed prefix")
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    try:
        job = build_job(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; no job has been submitted.")


if __name__ == "__main__":
    main()
