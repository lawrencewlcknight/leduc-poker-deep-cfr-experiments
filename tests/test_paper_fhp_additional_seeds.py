"""Replication identity, runtime fidelity, and independent seed execution."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds import config
from experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds import verify_reference as verifier
from gcp import deep_cfr_paper_fhp_additional_seeds_36h_batch as extension

ROOT = Path(__file__).resolve().parents[1]


def arguments(*extra):
    return extension.make_parser().parse_args([
        "--run-id", "exp34-test", "--output", "job.json", *extra,
    ])


def script(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_four_separate_parallel_vms_retain_original_budget_and_resources():
    job = extension.build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 4
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 8000, "memoryMib": 60000}
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "345600s"
    allocation = job["allocationPolicy"]
    assert allocation["location"]["allowedLocations"] == ["regions/us-central1"]
    assert allocation["serviceAccount"]["email"] == config.SERVICE_ACCOUNT
    policy = allocation["instances"][0]["policy"]
    assert policy["machineType"] == "n2-highmem-8"
    assert policy["bootDisk"] == {"sizeGb": 200, "type": "pd-balanced", "image": config.BOOT_IMAGE}
    text = script(job)
    assert 'SEEDS=(2025 31415 27182 16180)' in text
    assert f'checkout --detach {config.ORIGINAL_COMMIT}' in text
    call = text.rsplit("python -m ", 1)[1]
    assert call.startswith(config.TRAINING_MODULE + " train")
    assert "--training-hours 36.0 --device cpu --torch-num-threads 8" in call
    assert "--smoke" not in call and "--resume" not in call and "--max-iterations" not in call
    assert "--if-generation-match=0" in text
    assert 'exit "$training_exit"' in text and 'exit "$upload_exit"' in text
    assert "gcloud batch jobs submit" not in text
    assert config.REFERENCE_ENVIRONMENT_PATH.read_text().strip() in text


@pytest.mark.parametrize("extra", [(), ("--kind", "smoke"),
                                   ("--resume", "--seeds", "31415,16180")])
def test_shell_cli_and_recovery_contract(extra, tmp_path):
    job = extension.build_job(arguments(*extra))
    text = script(job)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    if "--resume" in extra:
        assert job["taskGroups"][0]["taskCount"] == 2
        assert 'test -f "$OUTPUT_DIR/checkpoints/latest.pt"' in text
        assert '--sync-uri "$REMOTE_TASK" --resume' in text
    if "--kind" in extra:
        assert job["taskGroups"][0]["taskCount"] == 1
        assert "--training-hours 1e-05" in text and "--smoke" in text
    output = tmp_path / "job.json"
    subprocess.run([sys.executable, str(Path(extension.__file__)),
                    "--run-id", "exp34-test", "--output", str(output), *extra], check=True)
    assert json.loads(output.read_text()) == job


@pytest.mark.parametrize("seed_text", ["1234", "2025,1234", "0", "2025,2025", "-1"])
def test_cannot_rerun_original_seed_or_duplicate_seeds(seed_text):
    with pytest.raises((ValueError, SystemExit)):
        extension.build_job(arguments("--seeds", seed_text))


@pytest.mark.parametrize("extra", [("--run-id", config.ORIGINAL_RUN_ID),
                                   ("--run-id", "exp34-../unsafe"),
                                   ("--kind", "smoke", "--resume")])
def test_rejects_output_collisions_and_smoke_resume(extra):
    with pytest.raises(ValueError):
        extension.build_job(arguments(*extra))


def test_worker_task_indices_select_exactly_four_missing_seeds():
    text = script(extension.build_job(arguments()))
    # Execute the actual task-selection code; no setup/cloud commands are reached.
    selection = text.split('WORK_ROOT=', 1)[0] + '\nprintf "%s" "$SOURCE_SEED"\n'
    for index, seed in enumerate(config.ADDITIONAL_SEEDS):
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={index}\n" + selection],
                                capture_output=True, text=True, check=True)
        assert result.stdout == str(seed)
    for invalid in ("4", "-1", "bad"):
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={invalid}\n" + selection],
                                capture_output=True, text=True)
        assert result.returncode == 2


def test_lock_and_recorded_source_hashes_match_original_commit():
    lock = config.REFERENCE_ENVIRONMENT_PATH.read_bytes()
    assert hashlib.sha256(lock).hexdigest() == config.REFERENCE_ENVIRONMENT_SHA256
    pins = verifier.pinned_packages(lock.decode())
    assert pins["torch"] == "2.15.0+cpu" and pins["open-spiel"] == "2.0.2"
    for relative, expected in config.SOURCE_SHA256.items():
        original = subprocess.check_output(["git", "show", f"{config.ORIGINAL_COMMIT}:{relative}"], cwd=ROOT)
        assert hashlib.sha256(original).hexdigest() == expected


@pytest.mark.parametrize("mismatch", [None, "lock", "source", "python", "commit", "package"])
def test_preflight_fails_on_reference_drift(tmp_path, monkeypatch, mismatch):
    source = tmp_path / "trainer.py"
    source.write_text("original\n")
    lock = tmp_path / "requirements.txt"
    lock.write_text("example==1.2.3\n")
    reference = {"source_sha256": {"trainer.py": hashlib.sha256(source.read_bytes()).hexdigest()},
                 "reference_environment_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
                 "original_commit": "a" * 40, "python_version": "3.11.2"}
    monkeypatch.setattr(verifier.platform, "python_version", lambda: "3.12.2" if mismatch == "python" else "3.11.2")
    monkeypatch.setattr(verifier.subprocess, "check_output", lambda *a, **k: ("b" if mismatch == "commit" else "a") * 40)
    monkeypatch.setattr(verifier.importlib.metadata, "version", lambda name: "2.0" if mismatch == "package" else "1.2.3")
    if mismatch == "lock":
        lock.write_text("example==2.0\n")
    if mismatch == "source":
        source.write_text("changed\n")
    if mismatch:
        with pytest.raises(ValueError):
            verifier.verify_reference(tmp_path, lock, reference)
    else:
        assert verifier.verify_reference(tmp_path, lock, reference)["verified"]


@pytest.mark.smoke
def test_original_committed_trainer_runs_four_independent_seed_smokes(tmp_path):
    import torch

    archive = subprocess.check_output(["git", "archive", config.ORIGINAL_COMMIT], cwd=ROOT)
    repository = tmp_path / "original"
    repository.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(repository, filter="data")
    weights = []
    for seed in config.ADDITIONAL_SEEDS:
        output = tmp_path / f"seed_{seed}"
        subprocess.run([sys.executable, "-m", config.TRAINING_MODULE, "train", "--smoke",
                        "--seed", str(seed), "--output-dir", str(output)],
                       cwd=repository, check=True, capture_output=True, text=True)
        summary = json.loads((output / "analysis/training_summary.json").read_text())
        assert summary["status"] == "complete" and summary["seed"] == seed
        assert summary["experiment_id"] == 31 and summary["smoke"]
        assert summary["resume_count"] == 0
        checkpoint = torch.load(output / "checkpoints/latest.pt", weights_only=False, map_location="cpu")
        assert checkpoint["run"]["seed"] == seed
        policy = torch.load(output / summary["policy_snapshot_path"], weights_only=False, map_location="cpu")
        weights.append(torch.cat([v.flatten() for v in policy["policy_state_dict"].values()]))
        rows = json.loads((output / "analysis/checkpoint_metrics.json").read_text())
        assert rows and all(row["seed"] == seed for row in rows)
        assert all(row["exploitability"] == row["nash_conv"] / 2 for row in rows)
    assert not (tmp_path / "seed_1234").exists()
    assert all(not torch.equal(left, right) for i, left in enumerate(weights) for right in weights[i + 1:])
