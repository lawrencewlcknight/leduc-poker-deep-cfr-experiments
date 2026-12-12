#!/usr/bin/env python3
"""Prepare immutable source and five concurrent one-seed Batch tasks (Exp. 33)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

SEEDS = (1234, 2025, 31415, 27182, 16180)
DEFAULT_PROJECT = "praxis-citron-391817"
DEFAULT_REGION = "us-central1"
DEFAULT_SERVICE_ACCOUNT = f"leduc-experiment-runner@{DEFAULT_PROJECT}.iam.gserviceaccount.com"
MODULE = "experiments.leduc_poker.deep_cfr_selected_36h.run"
NEW_PATHS = ("experiments/leduc_poker/deep_cfr_selected_36h",
             "gcp/deep_cfr_selected_36h_batch.py", "tests/test_selected_36h.py")


def prepare_source(root, destination):
    """Base on committed HEAD; overlay only files belonging to this experiment.

    Unrelated working-tree edits are deliberately excluded from cloud source.
    """
    root, destination = Path(root), Path(destination)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "HEAD"], cwd=root)
    overlay = {}
    for relative in NEW_PATHS:
        p = root / relative
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for file in files:
            if file.is_file() and file.suffix in {".py", ".md"}:
                overlay[str(file.relative_to(root))] = file.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as original, tarfile.open(destination, "w:gz") as out:
        for member in original:
            if member.name not in overlay:
                out.addfile(member, original.extractfile(member) if member.isfile() else None)
        for name, data in overlay.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), 0o644
            out.addfile(member, io.BytesIO(data))
        data = json.dumps({"base_commit": base_sha, "overlay_sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in overlay.items()
        }}, indent=2).encode()
        member = tarfile.TarInfo("experiment33_source_manifest.json")
        member.size = len(data)
        out.addfile(member, io.BytesIO(data))
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def build_job(*, source_uri, source_sha256, output_uri,
              service_account=DEFAULT_SERVICE_ACCOUNT,
              region=DEFAULT_REGION, kind="train", training_hours=36.0):
    if kind not in {"train", "smoke", "pilot"}:
        raise ValueError("Invalid kind")
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("SHA256 is required")
    if not source_uri.startswith("gs://") or not output_uri.startswith("gs://"):
        raise ValueError("GCS source and output are required")
    if not 0 < training_hours <= 72:
        raise ValueError("Invalid training budget")
    q = shlex.quote
    seeds = SEEDS if kind == "train" else SEEDS[:1]
    flags = " --smoke --max-blocks 3" if kind == "smoke" else " --max-blocks 1" if kind == "pilot" else ""
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/exp33-matplotlib XDG_CACHE_HOME=/tmp/exp33-cache
export PIP_CACHE_DIR=/tmp/exp33-pip-cache
SEEDS=({' '.join(map(str, seeds))})
TASK_INDEX="${{BATCH_TASK_INDEX:-0}}"
[[ "$TASK_INDEX" =~ ^[0-9]+$ ]] && (( TASK_INDEX < ${{#SEEDS[@]}} ))
SOURCE_SEED="${{SEEDS[$TASK_INDEX]}}"
export PYTHONHASHSEED="$SOURCE_SEED"
WORK_ROOT="/workspace/exp33-$TASK_INDEX"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_DIR="$WORK_ROOT/output"
REMOTE_TASK={q(output_uri.rstrip('/'))}/seed_$SOURCE_SEED
mkdir -p "$REPOSITORY" "$OUTPUT_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
printf '%s\\n' "$SOURCE_SEED" > "$WORK_ROOT/claim.txt"
gcloud storage cp --if-generation-match=0 "$WORK_ROOT/claim.txt" "$REMOTE_TASK/cloud_run_claim.txt"
gcloud storage cp {q(source_uri)} "$WORK_ROOT/source.tar.gz"
printf '%s  %s\\n' {q(source_sha256)} "$WORK_ROOT/source.tar.gz" | sha256sum --check
tar -xzf "$WORK_ROOT/source.tar.gz" -C "$REPOSITORY"
cp "$REPOSITORY/experiment33_source_manifest.json" "$OUTPUT_DIR/"
publish_on_exit() {{
  code=$?
  trap - EXIT
  set +e
  gcloud storage rsync --recursive --exclude='(^|/).*\\.tmp$' "$OUTPUT_DIR" "$REMOTE_TASK"
  upload_code=$?
  if (( code != 0 )); then exit "$code"; fi
  exit "$upload_code"
}}
trap publish_on_exit EXIT
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y python3-venv python3-pip python3-dev ca-certificates time
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
# Match the original study's PyTorch/OpenSpiel versions, using CPU wheels.
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
printf '%s\\n' 'torch==2.8.0' 'torchvision==0.23.0' 'open_spiel==1.6.3' > "$WORK_ROOT/constraints.txt"
python -m pip install -r "$REPOSITORY/requirements.txt" -c "$WORK_ROOT/constraints.txt" pytest==8.4.2
python -m pip install --no-deps --no-build-isolation -e "$REPOSITORY"
python -m pip check
python -m pip freeze --exclude-editable > "$OUTPUT_DIR/environment_requirements.txt"
cd "$REPOSITORY"
python -m pytest tests/test_selected_36h.py -q
/usr/bin/time -v -o "$OUTPUT_DIR/resource_usage.txt" \\
  python -m {MODULE} --output-dir "$OUTPUT_DIR" --seed "$SOURCE_SEED" \\
  --training-hours {training_hours} --torch-threads 4 --sync-uri "$REMOTE_TASK"{flags}
'''
    return {
        "taskGroups": [{"taskCount": len(seeds), "parallelism": len(seeds),
                        "taskCountPerNode": 1,
                        "taskSpec": {"runnables": [{"script": {"text": script}}],
                                     "computeResource": {"cpuMilli": 4000, "memoryMib": 16000},
                                     "maxRetryCount": 0,
                                     "maxRunDuration": "158400s" if kind == "train" else "7200s"}}],
        "allocationPolicy": {"location": {"allowedLocations": [f"regions/{region}"]},
            "serviceAccount": {"email": service_account},
            "instances": [{"policy": {"machineType": "n2-standard-4",
                "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 200, "type": "pd-balanced"}}}]},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "deep-cfr-exp33-selected-36h", "stage": kind},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-archive", type=Path, required=True)
    p.add_argument("--source-uri", required=True)
    p.add_argument("--output-uri", required=True)
    p.add_argument("--service-account", default=DEFAULT_SERVICE_ACCOUNT)
    p.add_argument("--region", default=DEFAULT_REGION)
    p.add_argument("--kind", choices=("smoke", "pilot", "train"), default="train")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    digest = prepare_source(Path(__file__).resolve().parents[1], args.source_archive)
    job = build_job(source_uri=args.source_uri, source_sha256=digest,
                    output_uri=args.output_uri, service_account=args.service_account,
                    region=args.region, kind=args.kind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    print(json.dumps({"source_sha256": digest, "job_json": str(args.output)}))


if __name__ == "__main__":
    main()
