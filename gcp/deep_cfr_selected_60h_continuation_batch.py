#!/usr/bin/env python3
"""Prepare Experiment 37 locally. Submission is a separate action."""
import argparse
import json
import re
import shlex
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.leduc_poker.deep_cfr_selected_60h_continuation import config, worker
from gcp.deep_cfr_paper_fhp_36h_batch import parse_seeds
from gcp.deep_cfr_selected_36h_batch import DEFAULT_SERVICE_ACCOUNT, MODULE


def build_job(run_id, *, resume=False, seeds=None):
    if not re.fullmatch(r"exp37-[a-z0-9]+(?:-[a-z0-9]+)*", run_id) or len(run_id) > 55:
        raise ValueError("Use a new exp37- run ID of at most 55 lowercase letters, digits and hyphens")
    seeds = config.SEEDS if seeds is None else tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(config.SEEDS):
        raise ValueError("Use distinct Experiment 33 seeds")
    if not resume and set(seeds) != set(config.SEEDS):
        raise ValueError("Initial continuation requires all five seeds")
    manifest = config.parent_manifest()
    contract = config.contract(run_id)
    records = manifest["seeds"]
    targets = [str(contract["target_hours_by_seed"][str(s)]) for s in seeds]
    uris = [records[str(s)]["checkpoint"]["uri"] for s in seeds]
    source = manifest["source"]
    q = shlex.quote
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/exp37-matplotlib XDG_CACHE_HOME=/tmp/exp37-cache
SEEDS=({shlex.join(map(str, seeds))})
TARGETS=({shlex.join(targets)})
CHECKPOINTS=({shlex.join(uris)})
INDEX="${{BATCH_TASK_INDEX:?Missing Batch task index}}"
if [[ ! "$INDEX" =~ ^[0-9]+$ ]] || (( INDEX >= ${{#SEEDS[@]}} )); then
  echo "Invalid Batch task index: $INDEX" >&2
  exit 2
fi
SEED="${{SEEDS[$INDEX]}}"
TARGET="${{TARGETS[$INDEX]}}"
CHECKPOINT="${{CHECKPOINTS[$INDEX]}}"
export PYTHONHASHSEED="$SEED"
PARENT={q(manifest["parent_uri"])}/seed_$SEED
REMOTE={q(contract["output_uri"])}/seed_$SEED
WORK="/workspace/{run_id}-$INDEX"
REPO="$WORK/repository"
OUT="$WORK/output"
mkdir -p "$REPO" "$OUT" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
cat > "$WORK/worker.py" <<'EXP37_WORKER'
{Path(worker.__file__).read_text().rstrip()}
EXP37_WORKER
cat > "$WORK/parent_manifest.json" <<'EXP37_PARENT'
{config.MANIFEST.read_text().rstrip()}
EXP37_PARENT
cat > "$WORK/continuation.json" <<'EXP37_CONTRACT'
{json.dumps(contract, indent=2)}
EXP37_CONTRACT
cat > "$WORK/environment_requirements.txt" <<'EXP37_LOCK'
{config.LOCK.read_text().rstrip()}
EXP37_LOCK
gcloud storage cp {q(source["uri"])} "$WORK/source.tar.gz"
printf '%s  %s\\n' {q(source["sha256"])} "$WORK/source.tar.gz" | sha256sum --check
tar -xzf "$WORK/source.tar.gz" -C "$REPO"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y python3-venv python3-pip python3-dev ca-certificates time
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK/venv"
source "$WORK/venv/bin/activate"
cd "$REPO"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation \\
  --extra-index-url https://download.pytorch.org/whl/cpu -r "$WORK/environment_requirements.txt"
python -m pip install --no-deps --no-build-isolation -e "$REPO"
python -m pip check
python -m pytest tests/test_selected_36h.py -q
if [[ {int(resume)} = 1 ]]; then
  gcloud storage rsync --recursive "$REMOTE" "$OUT"
else
  mkdir -p "$OUT/checkpoints"
  gcloud storage rsync --recursive --exclude='^checkpoints/.*[.]pt$' "$PARENT" "$OUT"
  gcloud storage cp "$CHECKPOINT" "$OUT/checkpoints/latest.pt"
fi
python "$WORK/worker.py" prepare --output "$OUT" --seed "$SEED"{' --recovery' if resume else ''}
if [[ {int(resume)} = 0 ]]; then
  gcloud storage cp --if-generation-match=0 "$OUT/cloud_run_claim.json" "$REMOTE/cloud_run_claim.json"
fi
cp "$WORK/parent_manifest.json" "$OUT/parent_manifest.json"
cp "$WORK/worker.py" "$OUT/continuation_worker.py"
python -m pip freeze --exclude-editable > "$OUT/environment_requirements.txt"
publish() {{
  gcloud storage rsync --recursive --exclude='(^|/).*[.]tmp$' "$OUT" "$REMOTE"
}}
on_exit() {{
  code=$?
  trap - EXIT
  set +e
  publish
  upload_code=$?
  if (( code != 0 )); then exit "$code"; fi
  exit "$upload_code"
}}
trap on_exit EXIT
# Make recovery possible even before the first six-hour checkpoint.
if [[ {int(resume)} = 0 ]]; then publish; fi
/usr/bin/time -v -o "$OUT/resource_usage.txt" \\
  python -m {MODULE} --output-dir "$OUT" --seed "$SEED" --resume \\
  --training-hours "$TARGET" --torch-threads 4 --sync-uri "$REMOTE"
python "$WORK/worker.py" report --output "$OUT" --seed "$SEED"
'''
    return {
        "taskGroups": [{"taskCount": len(seeds), "parallelism": len(seeds), "taskCountPerNode": 1,
                        "taskSpec": {"runnables": [{"script": {"text": script}}],
                                     "computeResource": {"cpuMilli": 4000, "memoryMib": 16000},
                                     "maxRunDuration": f"{config.MAX_WALL_HOURS * 3600}s",
                                     "maxRetryCount": 0}}],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"regions/{config.DEFAULT_REGION}"]},
            "serviceAccount": {"email": DEFAULT_SERVICE_ACCOUNT},
            "instances": [{"policy": {"machineType": contract["machine_type"],
                                      "provisioningModel": "STANDARD",
                                      "bootDisk": {"image": config.BOOT_IMAGE, "sizeGb": 200,
                                                   "type": "pd-balanced"}}}]},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "deep-cfr-exp37-selected-60h", "parent": "deep-cfr-exp33", "stage": "train"},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Recover an interrupted Experiment 37 run")
    parser.add_argument("--seeds", type=parse_seeds, help="All five by default. Subsets only for recovery.")
    args = parser.parse_args(argv)
    try:
        job = build_job(args.run_id, resume=args.resume, seeds=args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    count = job["taskGroups"][0]["taskCount"]
    print(f"Prepared {args.output} for {count} seeds. No job submitted.")


if __name__ == "__main__":
    main()
