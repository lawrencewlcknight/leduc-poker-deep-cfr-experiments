"""Continuation boundaries, source preservation and exact five-seed execution."""
import base64
import copy
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import torch

from experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation import config, worker
from experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation.analyse import analyse
from gcp import deep_cfr_paper_fhp_72h_continuation_batch as batch

ROOT = Path(__file__).resolve().parents[1]


def arguments(*extra):
    return batch.make_parser().parse_args(["--run-id", "exp35-test", "--output", "job.json", *extra])


def script(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_five_independent_workers_continue_to_72_on_same_hardware():
    job = batch.build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5 and group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 4000, "memoryMib": 16000}
    assert group["taskSpec"]["maxRunDuration"] == "345600s"
    assert group["taskSpec"]["maxRetryCount"] == 0
    allocation = job["allocationPolicy"]
    assert allocation["location"]["allowedLocations"] == ["regions/us-central1"]
    assert allocation["serviceAccount"]["email"] == config.parent.SERVICE_ACCOUNT
    policy = allocation["instances"][0]["policy"]
    assert policy["machineType"] == "n2-standard-4"
    assert policy["bootDisk"]["image"] == config.parent.BOOT_IMAGE
    text = script(job)
    assert config.parent.ORIGINAL_COMMIT in text
    assert config.parent.REFERENCE_ENVIRONMENT_PATH.read_text().strip() in text
    assert '--seed "$SEED" --resume' in text
    assert '--training-hours 72.0 --device cpu --torch-num-threads 4' in text
    assert 'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4' in text
    assert 'gcloud storage cp "$CHECKPOINT_URI" "$OUTPUT_DIR/checkpoints/latest.pt"' in text
    assert '--exclude=\'^checkpoints/\'' in text
    assert '--if-generation-match=0' in text
    assert '"$OUTPUT_DIR" "$REMOTE_TASK"' in text
    assert '"$OUTPUT_DIR" "$PARENT_SEED"' not in text
    assert 'gcloud batch jobs submit' not in text
    assert 'exit "$training_exit"' in text and 'exit "$upload_exit"' in text


@pytest.mark.parametrize("extra", [(), ("--resume", "--seeds", "2025,16180")])
def test_generated_shell_and_cli(extra, tmp_path):
    job = batch.build_job(arguments(*extra))
    text = script(job)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    output = tmp_path / "job.json"
    subprocess.run([sys.executable, str(Path(batch.__file__)), "--run-id", "exp35-test",
                    "--output", str(output), *extra], check=True)
    assert json.loads(output.read_text()) == job
    if extra:
        assert job["taskGroups"][0]["taskCount"] == 2
        assert '--run-id "$RUN_ID" --resume' in text


def test_exact_parent_manifest_and_task_index_mapping():
    manifest = config.parent_manifest()
    assert set(manifest["seeds"]) == set(map(str, config.SEEDS))
    for seed, record in manifest["seeds"].items():
        assert record["checkpoint"]["uri"].endswith("#" + record["checkpoint"]["generation"])
        assert record["checkpoint"]["md5_base64"]
        assert record["endpoint"]["iteration"] in (63, 65, 69, 73, 74)
    text = script(batch.build_job(arguments()))
    selection = text.split("RUN_ID=", 1)[0] + '\nprintf "%s" "$SEED"\n'
    for index, seed in enumerate(config.SEEDS):
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={index}\n" + selection],
                                capture_output=True, text=True, check=True)
        assert result.stdout == str(seed)
    for invalid in ("5", "-1", "invalid"):
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={invalid}\n" + selection],
                                capture_output=True, text=True)
        assert result.returncode == 2


@pytest.mark.parametrize("extra", [("--seeds", "1234"), ("--seeds", "1234,1234"),
                                   ("--resume", "--seeds", "999"),
                                   ("--run-id", config.PARENT_RUN_ID),
                                   ("--run-id", "exp35-../bad"),
                                   ("--run-id", "exp35-" + "a"*60)])
def test_rejects_wrong_cohorts_and_output_collisions(extra):
    with pytest.raises((ValueError, SystemExit)):
        batch.build_job(arguments(*extra))


def parent_fixture(root):
    cohort = config.cohort_metadata()
    record = copy.deepcopy(config.parent_manifest()["seeds"]["1234"])
    state = {"seed": 1234, "smoke": False, "resume_count": 0,
             "requested_training_hours": 36.0,
             "active_training_seconds": record["endpoint"]["active_training_seconds"],
             "policy_fitting_seconds": record["endpoint"]["policy_fitting_seconds"],
             "training_config": {"torch_num_threads": 4}, "recording_config": {"interval": 1800},
             "sessions": [{"device": "cpu"}],
             "provenance": {"git_commit": cohort["original_commit"], "source_sha256": cohort["source_sha256"]},
             "metrics": [{"exploitability": record["endpoint"]["exploitability"]}]}
    payload = {"type": "deep_cfr_paper_fhp_training_state", "version": 1, "run": state,
               "solver": {"completed_iterations": record["endpoint"]["iteration"],
                          "nodes_touched": record["endpoint"]["nodes_touched"],
                          "weights": torch.tensor([1.0, 2.0])}}
    checkpoint = root / "checkpoints/latest.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(payload, checkpoint)
    metadata = {"status": "complete", "seed": 1234, "training_config": state["training_config"],
                "recording_config": state["recording_config"]}
    worker.write_json(root / "experiment_metadata.json", metadata)
    worker.write_json(root / "analysis/training_summary.json", {"status": "complete", "seed": 1234})
    record["metadata_sha256"] = {p: worker.digest(root/p).hex() for p in
                                  ("experiment_metadata.json", "analysis/training_summary.json")}
    record["checkpoint"].update(size=checkpoint.stat().st_size,
                               md5_base64=base64.b64encode(worker.digest(checkpoint, "md5")).decode())
    manifest = {"parent_uri": "gs://parent/run", "parent_run_id": config.PARENT_RUN_ID,
                "seeds": {"1234": record}}
    return cohort, manifest, payload


def test_import_preserves_full_checkpoint_and_parent_results(tmp_path):
    parent = tmp_path / "parent"
    cohort, manifest, payload = parent_fixture(parent)
    original = {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    child = tmp_path / "child"
    shutil.copytree(parent, child)
    worker.prepare(child, 1234, "exp35-test", cohort, manifest)
    assert (child / "checkpoints/latest.pt").read_bytes() == original["checkpoints/latest.pt"]
    assert (child / "checkpoints/end_36h.pt").read_bytes() == original["checkpoints/latest.pt"]
    assert worker.read_json(child / "cloud_run_claim.json")["training_hours"] == 72
    assert (child / "parent_reference/experiment_metadata.json").read_bytes() == original["experiment_metadata.json"]
    # Atomic checkpoint replacement must leave the imported 36-hour hard link intact.
    replacement = child / "checkpoints/new.pt"
    torch.save({"new": True}, replacement)
    replacement.replace(child / "checkpoints/latest.pt")
    assert (child / "checkpoints/end_36h.pt").read_bytes() == original["checkpoints/latest.pt"]
    assert {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()} == original


@pytest.mark.parametrize("mismatch", ["metadata", "bytes", "seed", "smoke", "threads", "iteration", "time", "source"])
def test_parent_drift_is_rejected_before_continuation(tmp_path, mismatch):
    cohort, manifest, payload = parent_fixture(tmp_path)
    record = manifest["seeds"]["1234"]
    checkpoint = tmp_path / "checkpoints/latest.pt"
    if mismatch == "metadata":
        (tmp_path / "experiment_metadata.json").write_text("{}")
    elif mismatch == "bytes":
        with checkpoint.open("ab") as stream:
            stream.write(b"changed")
    else:
        if mismatch == "seed": payload["run"]["seed"] = 2025
        if mismatch == "smoke": payload["run"]["smoke"] = True
        if mismatch == "threads": payload["run"]["training_config"]["torch_num_threads"] = 8
        if mismatch == "iteration": payload["solver"]["completed_iterations"] -= 1
        if mismatch == "time": payload["run"]["active_training_seconds"] -= 1
        if mismatch == "source": payload["run"]["provenance"]["git_commit"] = "wrong"
        torch.save(payload, checkpoint)
        record["checkpoint"].update(size=checkpoint.stat().st_size,
            md5_base64=base64.b64encode(worker.digest(checkpoint, "md5")).decode())
    with pytest.raises(ValueError):
        worker.prepare(tmp_path, 1234, "exp35-test", cohort, manifest)
    assert not (tmp_path / "continuation_origin.json").exists()


def test_recovery_requires_same_fork_and_retains_original_state(tmp_path):
    cohort, manifest, payload = parent_fixture(tmp_path)
    worker.prepare(tmp_path, 1234, "exp35-test", cohort, manifest)
    worker.prepare(tmp_path, 1234, "exp35-test", cohort, manifest, resume=True)
    with pytest.raises(ValueError, match="same continuation"):
        worker.prepare(tmp_path, 1234, "exp35-another", cohort, manifest, resume=True)
    payload["run"]["active_training_seconds"] = 72*3600
    with pytest.raises(ValueError, match="already reached"):
        worker.validate_state(payload, 1234, cohort, manifest["seeds"]["1234"]["endpoint"], fresh=False)


def test_reporting_uses_actual_first_crossings_and_requires_all_five(tmp_path):
    manifest = config.parent_manifest()
    for seed in config.SEEDS:
        folder = tmp_path / f"seed_{seed}"
        parent = manifest["seeds"][str(seed)]["endpoint"]
        rows = []
        for i, h in enumerate([36, 48, 60, 66, 72]):
            rows.append({"seed": seed, "iteration": parent["iteration"] + 10*i,
                         "nodes_touched": parent["nodes_touched"] + 100000*i,
                         "training_hours": parent["active_training_seconds"]/3600 if i == 0 else h+0.1,
                         "exploitability": parent["exploitability"]/(i+1),
                         "nash_conv": 2*parent["exploitability"]/(i+1)})
        folder.mkdir()
        with (folder / "checkpoint_curves.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        worker.write_json(folder / "analysis/training_summary.json", {
            "status": "complete", "smoke": False, "seed": seed, "requested_training_hours": 72,
            "training_hours": 72.1, "active_training_seconds": 72.1*3600, "resume_count": 1,
            "policy_fitting_seconds": parent["policy_fitting_seconds"]+18*3600,
            "exploitability": rows[-1]["exploitability"]})
        result = worker.report(folder, seed, manifest)
        assert result["milestones"]["48"]["training_hours"] == 48.1
        assert result["additional_policy_fitting_hours"] == pytest.approx(18)
    aggregate = analyse(tmp_path)
    assert aggregate["change_36_to_72"]["improved_seeds"] == 5
    assert aggregate["milestones"]["72"]["n"] == 5
    (tmp_path / "seed_1234/analysis/continuation_summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        analyse(tmp_path)


@pytest.mark.smoke
def test_pinned_original_trainer_resumes_a_copied_state_to_larger_target(tmp_path):
    archive = subprocess.check_output(["git", "archive", config.parent.ORIGINAL_COMMIT], cwd=ROOT)
    repository = tmp_path / "original"
    repository.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(repository, filter="data")
    code = '''
from pathlib import Path
import shutil, torch
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import run_training
root = Path(__import__('sys').argv[1])
parent, child = root/'parent', root/'child'
first = run_training(output_dir=parent, seed=1234, smoke=True, training_hours=36,
                     max_iterations=2, checkpoint_interval_seconds=3600, torch_num_threads=4)
original = (parent/'checkpoints/latest.pt').read_bytes()
shutil.copytree(parent, child)
second = run_training(output_dir=child, seed=1234, smoke=True, training_hours=72,
                      max_iterations=3, checkpoint_interval_seconds=3600, torch_num_threads=4, resume=True)
assert second['requested_training_hours'] == 72 and second['resume_count'] == 1
assert second['iteration'] == 3 and second['nodes_touched'] > first['nodes_touched']
assert (parent/'checkpoints/latest.pt').read_bytes() == original
checkpoint = torch.load(child/'checkpoints/latest.pt', weights_only=False)
assert len(checkpoint['run']['iterations']) == 3
assert checkpoint['run']['sessions'][-1]['resume']
'''
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=repository,
                   capture_output=True, text=True, check=True)
