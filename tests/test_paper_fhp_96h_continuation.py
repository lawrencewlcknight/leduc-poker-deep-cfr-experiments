"""Experiment 36 resumes each saved learner for another full day of active training."""
import base64
import csv
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch

from experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation import worker
from experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation import config
from experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation.analyse import analyse
from gcp import deep_cfr_paper_fhp_96h_continuation_batch as batch

ROOT = Path(__file__).resolve().parents[1]


def job_for(*extra):
    args = batch.make_parser().parse_args(["--run-id", "exp36-test", "--output", "job.json", *extra])
    return batch.build_job(args)


@pytest.mark.parametrize("seeds", [config.SEEDS, (16180, 1234)])
def test_each_batch_task_uses_its_own_original_time_and_source(seeds, tmp_path):
    extra = [] if seeds == config.SEEDS else ["--resume", "--seeds", "16180,1234"]
    job = job_for(*extra)
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == len(seeds)
    assert group["taskCountPerNode"] == 1 and group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 4000, "memoryMib": 16000}
    policy = job["allocationPolicy"]
    assert policy["location"]["allowedLocations"] == ["regions/us-central1"]
    assert policy["instances"][0]["policy"]["machineType"] == "n2-standard-4"
    assert policy["serviceAccount"]["email"] == config.parent.SERVICE_ACCOUNT
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert '--seed "$SEED" --resume' in script
    assert '--training-hours "${TARGETS[$TASK_INDEX]}" --device cpu --torch-num-threads 4' in script
    assert "--if-generation-match=0" in script and "gcloud batch jobs submit" not in script
    assert config.parent.ORIGINAL_COMMIT in script
    assert config.parent.REFERENCE_ENVIRONMENT_PATH.read_text().strip() in script
    assert 'gcloud storage cp "$CHECKPOINT_URI" "$OUTPUT_DIR/checkpoints/latest.pt"' in script
    assert '--sync-uri "$REMOTE_TASK"' in script and '"$OUTPUT_DIR" "$PARENT_SEED"' not in script
    # Exercise the actual embedded files, including their trailing newlines.
    setup = script[script.index('cat > "$WORK_ROOT/worker.py"'):script.index("python -m pip install")]
    subprocess.run(["bash", "-e", "-c", 'WORK_ROOT="$1"\n' + setup, "setup", str(tmp_path)], check=True)
    cohort = worker.read_json(tmp_path / "cohort.json")
    assert cohort["output_bucket_location"] == "europe-west1"
    assert worker.digest(tmp_path / "parent_manifest.json").hex() == cohort["source_manifest_sha256"]
    assert worker.digest(tmp_path / "reference_environment_requirements.txt").hex() == config.parent.REFERENCE_ENVIRONMENT_SHA256
    selection = script.split("mkdir -p", 1)[0]
    for index, seed in enumerate(seeds):
        probe = selection + 'echo "$SEED" "${TARGETS[$TASK_INDEX]}" "$PARENT_SEED" "$REMOTE_TASK"'
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={index}\n" + probe],
                                capture_output=True, text=True, check=True)
        actual_seed, target, source, dest = result.stdout.split()
        record = config.parent_manifest()["seeds"][str(seed)]
        assert int(actual_seed) == seed
        assert float(target) * 3600 - record["endpoint"]["active_training_seconds"] == pytest.approx(86400)
        assert source == f"{config.parent.BUCKET_ROOT}/{config.PARENT_RUN_ID}/seed_{seed}"
        assert dest == f"{config.parent.BUCKET_ROOT}/exp36-test/seed_{seed}"
        uri = subprocess.check_output([sys.executable, str(tmp_path / "worker.py"), "checkpoint-uri",
                                       "--manifest", str(tmp_path / "parent_manifest.json"),
                                       "--seed", str(seed)], text=True).strip()
        assert uri == source + "/checkpoints/latest.pt#" + record["checkpoint"]["generation"]


@pytest.mark.parametrize("extra", [("--run-id", config.PARENT_RUN_ID), ("--seeds", "1234"),
                                   ("--resume", "--seeds", "1234,1234"), ("--resume", "--seeds", "999")])
def test_wrong_source_or_partial_initial_launch_is_rejected(extra):
    with pytest.raises((ValueError, SystemExit)):
        job_for(*extra)


def write_curve(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parent_fixture(folder, seed, manifest):
    record = manifest["seeds"][str(seed)]
    parent = record["endpoint"]
    cohort = config.cohort_metadata()
    state = {"seed": seed, "resume_count": 1, "requested_training_hours": 72, "smoke": False,
             "active_training_seconds": parent["active_training_seconds"],
             "policy_fitting_seconds": parent["policy_fitting_seconds"],
             "sessions": [{"device": "cpu"}], "training_config": {"torch_num_threads": 4},
             "recording_config": {"interval": 1800}, "metrics": [{"exploitability": parent["exploitability"]}],
             "provenance": {"git_commit": cohort["original_commit"], "source_sha256": cohort["source_sha256"]}}
    payload = {"type": "deep_cfr_paper_fhp_training_state", "version": 1, "run": state,
               "solver": {"completed_iterations": parent["iteration"], "nodes_touched": parent["nodes_touched"]}}
    checkpoint = folder / "checkpoints/latest.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(payload, checkpoint)
    record["checkpoint"].update(size=checkpoint.stat().st_size,
                                md5_base64=base64.b64encode(worker.digest(checkpoint, "md5")).decode())
    worker.write_json(folder / "experiment_metadata.json", {k: state[k] for k in ("training_config", "recording_config")})
    for name in ("training_summary", "continuation_summary"):
        worker.write_json(folder / f"analysis/{name}.json", {"status": "complete", "seed": seed})
    (folder / "parent_reference").mkdir()
    (folder / "parent_reference/resource_usage.txt").write_text("first stage")
    (folder / "resource_usage.txt").write_text("second stage")
    rows = [{"seed": seed, "iteration": parent["iteration"], "nodes_touched": parent["nodes_touched"],
             "training_hours": parent["active_training_seconds"]/3600, "exploitability": parent["exploitability"],
             "nash_conv": 2 * parent["exploitability"]}]
    rows.insert(0, dict(rows[0], iteration=65, nodes_touched=30000000, training_hours=36.1))
    write_curve(folder / "checkpoint_curves.csv", rows)
    record["metadata_sha256"] = {str(p.relative_to(folder)): worker.digest(p).hex()
                                 for p in folder.rglob("*") if p.is_file() and p != checkpoint}
    return payload, rows


def test_preserve_both_earlier_stages_and_recover_only_the_same_run(tmp_path):
    manifest, cohort = config.parent_manifest(), config.cohort_metadata()
    payload, _ = parent_fixture(tmp_path, 1234, manifest)
    endpoint = manifest["seeds"]["1234"]["endpoint"]
    checkpoint = tmp_path / "checkpoints/latest.pt"
    original = checkpoint.read_bytes()
    wrong = dict(cohort, target_hours_by_seed={"1234": 96.0})
    with pytest.raises(ValueError, match="full extension"):
        worker.prepare(tmp_path, 1234, "exp36-test", wrong, manifest)
    worker.prepare(tmp_path, 1234, "exp36-test", cohort, manifest)
    assert (tmp_path / "parent_reference/parent_reference/resource_usage.txt").read_text() == "first stage"
    assert (tmp_path / "parent_reference/resource_usage.txt").read_text() == "second stage"
    assert not (tmp_path / "analysis/continuation_summary.json").exists()
    assert checkpoint.read_bytes() == original
    payload["run"].update(active_training_seconds=84*3600, resume_count=2,
                          requested_training_hours=config.target_hours(endpoint))
    new = checkpoint.with_suffix(".tmp")
    torch.save(payload, new)
    new.replace(checkpoint)
    worker.prepare(tmp_path, 1234, "exp36-test", cohort, manifest, resume=True)
    assert (tmp_path / "checkpoints/end_72h.pt").read_bytes() == original
    with pytest.raises(ValueError, match="same continuation"):
        worker.prepare(tmp_path, 1234, "exp36-other", cohort, manifest, resume=True)
    payload["run"]["active_training_seconds"] = 97*3600
    with pytest.raises(ValueError, match="already reached"):
        worker.validate_state(payload, 1234, cohort, endpoint, fresh=False)
    payload["run"].update(requested_training_hours=72, resume_count=0,
                          active_training_seconds=endpoint["active_training_seconds"])
    with pytest.raises(ValueError, match="completed parent"):
        worker.validate_state(payload, 1234, cohort, endpoint, fresh=True)


def test_distinguish_96h_from_full_extension_and_require_all_five(tmp_path):
    manifest, cohort = config.parent_manifest(), config.cohort_metadata()
    for seed in config.SEEDS:
        folder = tmp_path / f"seed_{seed}"
        _, rows = parent_fixture(folder, seed, manifest)
        worker.prepare(folder, seed, "exp36-test", cohort, manifest)
        parent = manifest["seeds"][str(seed)]["endpoint"]
        for h, value in ((78.2, .082), (84.3, .081), (90.1, .08), (96.01, .075), (96.55, .078)):
            rows.append(dict(rows[-1], iteration=rows[-1]["iteration"]+1, nodes_touched=rows[-1]["nodes_touched"]+1,
                             training_hours=h, exploitability=value, nash_conv=2*value))
        write_curve(folder / "checkpoint_curves.csv", rows)
        summary = dict(rows[-1], status="complete", smoke=False, resume_count=2,
                       requested_training_hours=config.target_hours(parent), active_training_seconds=96.55*3600,
                       policy_fitting_seconds=parent["policy_fitting_seconds"]+12*3600)
        worker.write_json(folder / "analysis/training_summary.json", summary)
        worker.report(folder, seed, manifest)
    results = analyse(tmp_path)
    assert results["milestones"]["96"]["mean"] == .075
    assert results["final_exploitability"]["mean"] == .078
    assert results["change_72_to_final"]["mean"] == pytest.approx(.078 - results["milestones"]["72"]["mean"])
    assert results["additional_active_hours"]["mean"] > 24
    rows[0]["nodes_touched"] -= 1
    write_curve(folder / "checkpoint_curves.csv", rows)
    with pytest.raises(ValueError, match="parent evaluation history"):
        worker.report(folder, seed, manifest)
    (folder / "analysis/continuation_summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        analyse(tmp_path)


@pytest.mark.smoke
def test_original_trainer_can_resume_twice_and_preserve_solver_state(tmp_path):
    archive = subprocess.check_output(["git", "archive", config.parent.ORIGINAL_COMMIT], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tmp_path, filter="data")
    code = """
import shutil, torch
from pathlib import Path
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import run_training
def train(folder, hours, count, resume=False):
    return run_training(output_dir=folder, seed=1234, smoke=True, training_hours=hours,
                        max_iterations=count, torch_num_threads=4, resume=resume,
                        checkpoint_interval_seconds=3600)
train('first', 36, 2)
shutil.copytree('first', 'second')
train('second', 72, 3, True)
path = Path('second/checkpoints/latest.pt')
saved = path.read_bytes()
shutil.copytree('second', 'third')
summary = train('third', 96.1, 4, True)
assert path.read_bytes() == saved
assert summary['resume_count'] == 2 and summary['requested_training_hours'] == 96.1
baseline = train('baseline', 96.1, 4)
assert summary['nodes_touched'] == baseline['nodes_touched']
assert summary['exploitability'] == baseline['exploitability']
def load(folder):
    return torch.load(Path(folder)/'checkpoints/latest.pt', weights_only=False)
assert [s['target_training_hours'] for s in load('third')['run']['sessions']] == [36, 72, 96.1]
for a, b in zip(load('third')['solver']['advantage_networks'], load('baseline')['solver']['advantage_networks']):
    assert all(torch.equal(a[k], b[k]) for k in a)
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
