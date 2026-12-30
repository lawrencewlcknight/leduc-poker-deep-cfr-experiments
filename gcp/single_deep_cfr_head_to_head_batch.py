#!/usr/bin/env python3
"""Build one self-contained, evaluation-only Google Batch job for Experiment 39."""

import argparse
import base64
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from experiments.leduc_poker.single_deep_cfr_head_to_head import config
from gcp.deep_cfr_selected_36h_batch import DEFAULT_SERVICE_ACCOUNT

MODULE = "experiments.leduc_poker.single_deep_cfr_head_to_head"
MACHINE = "n2-standard-8"


def source_bundle():
    """Only include the evaluator and its dependencies, never local results or weights."""
    files = ["experiments/__init__.py", "experiments/leduc_poker/__init__.py"]
    for name in ("__init__", "constants", "evaluation", "experiment_utils", "networks",
                 "paper_fhp", "replay", "sd_cfr", "seeding", "snapshots", "solver"):
        files.append(f"deep_cfr_poker/{name}.py")
    for name in ("__init__", "config", "run"):
        files.append(f"experiments/leduc_poker/deep_cfr_paper_fhp_36h/{name}.py")
    for name in ("__init__.py", "config.py", "analysis.py", "run.py", "sources.json"):
        files.append(f"{MODULE.replace('.', '/')}/{name}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for path in files:
            z.writestr(zipfile.ZipInfo(path), (ROOT / path).read_bytes(), zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def build_job(run_id):
    if not re.fullmatch(r"exp39-[a-z0-9]+(?:-[a-z0-9]+)*", run_id) or len(run_id) > 63:
        raise ValueError("Use a new exp39- run ID with up to 63 lowercase letters, digits and hyphens")
    config.sources()
    bundle = source_bundle()
    digest = hashlib.sha256(bundle).hexdigest()
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
WORK=/workspace/{run_id}
DEST={config.BUCKET}/{run_id}
mkdir -p "$WORK"
cd "$WORK"
printf '%s\\n' '{digest}' > source.sha256
gcloud storage cp --if-generation-match=0 source.sha256 "$DEST/source.sha256"
base64 -d > source.zip <<'SOURCE'
{base64.b64encode(bundle).decode()}
SOURCE
printf '%s  source.zip\\n' '{digest}' | sha256sum --check
gcloud storage cp source.zip "$DEST/source.zip"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y python3-venv python3-pip ca-certificates time
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install numpy==1.26.4 scipy==1.15.3 open_spiel==1.6.3 absl-py ml-collections
python -m pip check
python -m zipfile -e source.zip source
cd source
/usr/bin/time -v -o "$WORK/resources.txt" python -m {MODULE}.run \\
    --inputs "$WORK/inputs" --output "$WORK/results" --fetch --workers 3
cd "$WORK/results"
cp "$WORK/resources.txt" analysis/
python -m pip freeze > analysis/environment.txt
gcloud storage rsync --recursive policy_tables "$DEST/policy_tables"
gcloud storage rsync --recursive analysis "$DEST/analysis"
sha256sum analysis/summary.json > SUCCESS
gcloud storage cp --if-generation-match=0 SUCCESS "$DEST/SUCCESS"
'''
    return {
        "taskGroups": [{"taskCount": 1, "parallelism": 1, "taskCountPerNode": 1,
                        "taskSpec": {"runnables": [{"script": {"text": script}}],
                                     "computeResource": {"cpuMilli": 8000, "memoryMib": 30000},
                                     "maxRunDuration": "10800s", "maxRetryCount": 0}}],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"regions/{config.REGION}"]},
            "serviceAccount": {"email": DEFAULT_SERVICE_ACCOUNT},
            "instances": [{"policy": {"machineType": MACHINE, "provisioningModel": "STANDARD",
                                      "bootDisk": {"sizeGb": 60, "type": "pd-balanced"}}}]},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "exp39-sdcfr", "stage": "head-to-head"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    job = build_job(args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    print(f"Prepared {args.output}. No job submitted.")


if __name__ == "__main__":
    main()
