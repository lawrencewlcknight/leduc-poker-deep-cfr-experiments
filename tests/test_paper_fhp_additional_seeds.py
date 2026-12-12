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


def test_five_separate_parallel_vms_use_requested_resources_and_original_budget():
    job = extension.build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 4000, "memoryMib": 16000}
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "345600s"
    allocation = job["allocationPolicy"]
    assert allocation["location"]["allowedLocations"] == ["regions/us-central1"]
    assert allocation["serviceAccount"]["email"] == config.SERVICE_ACCOUNT
    policy = allocation["instances"][0]["policy"]
    assert policy["machineType"] == "n2-standard-4"
    assert policy["bootDisk"] == {"sizeGb": 200, "type": "pd-balanced", "image": config.BOOT_IMAGE}
    text = script(job)
    assert 'SEEDS=(1234 2025 31415 27182 16180)' in text
    assert 'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4' in text
    assert '/usr/bin/time -v -o "$OUTPUT_DIR/resource_usage.txt"' in text
    assert f'checkout --detach {config.ORIGINAL_COMMIT}' in text
    call = text.rsplit("python -m ", 1)[1]
    assert call.startswith(config.TRAINING_MODULE + " train")
    assert "--training-hours 36.0 --device cpu --torch-num-threads 4" in call
    assert "--smoke" not in call and "--resume" not in call and "--max-iterations" not in call
    assert "--if-generation-match=0" in text
    assert 'exit "$training_exit"' in text and 'exit "$upload_exit"' in text
    assert "gcloud batch jobs submit" not in text
    assert config.REFERENCE_ENVIRONMENT_PATH.read_text().strip() in text
    cohort = json.loads(text.split("<<'EXP34_COHORT'\n", 1)[1].split("\nEXP34_COHORT", 1)[0])
    assert cohort["seeds"] == [1234, 2025, 31415, 27182, 16180]
    assert cohort["reuse_original_seed"] is False
    assert cohort["machine_type"] == "n2-standard-4" and cohort["torch_num_threads"] == 4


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


@pytest.mark.parametrize("seed_text", ["1234", "2025,31415,27182,16180", "0", "2025,2025", "-1"])
def test_fresh_training_requires_complete_unique_cohort(seed_text):
    with pytest.raises((ValueError, SystemExit)):
        extension.build_job(arguments("--seeds", seed_text))


@pytest.mark.parametrize("extra", [("--run-id", config.ORIGINAL_RUN_ID),
                                   ("--run-id", "exp34-../unsafe"),
                                   ("--kind", "smoke", "--resume")])
def test_rejects_output_collisions_and_smoke_resume(extra):
    with pytest.raises(ValueError):
        extension.build_job(arguments(*extra))


def test_worker_task_indices_select_exactly_five_cohort_seeds():
    text = script(extension.build_job(arguments()))
    # Execute the actual task-selection code; no setup/cloud commands are reached.
    selection = text.split('WORK_ROOT=', 1)[0] + '\nprintf "%s" "$SOURCE_SEED"\n'
    for index, seed in enumerate(config.SEEDS):
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={index}\n" + selection],
                                capture_output=True, text=True, check=True)
        assert result.stdout == str(seed)
    for invalid in ("5", "-1", "bad"):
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


@pytest.mark.parametrize("mismatch", [None, "legacy", "machine_type", "torch_num_threads"])
def test_resume_requires_same_cohort_and_hardware(tmp_path, monkeypatch, mismatch):
    (tmp_path / "cohort.json").write_text(json.dumps(config.cohort_metadata()))
    monkeypatch.setattr(verifier, "verify_reference", lambda *args: {"verified": True})
    argv = ["verify_reference.py", str(ROOT), str(tmp_path), "1234", "exp34-test", "train", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    verifier.main()
    claim_path = tmp_path / "cloud_run_claim.json"
    claim = json.loads(claim_path.read_text())
    assert claim["seed"] == 1234 and claim["cohort_version"] == 2
    if mismatch == "legacy":
        for field in ("cohort_version", "machine_type", "torch_num_threads", "training_hours"):
            del claim[field]
    elif mismatch == "machine_type":
        claim[mismatch] = "n2-highmem-8"
    elif mismatch == "torch_num_threads":
        claim[mismatch] = 8
    claim_path.write_text(json.dumps(claim))
    argv[-1] = "1"
    if mismatch:
        with pytest.raises(ValueError, match="cohort, hardware"):
            verifier.main()
    else:
        verifier.main()


@pytest.mark.smoke
def test_original_committed_trainer_runs_five_independent_seed_smokes(tmp_path):
    import torch

    archive = subprocess.check_output(["git", "archive", config.ORIGINAL_COMMIT], cwd=ROOT)
    repository = tmp_path / "original"
    repository.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(repository, filter="data")
    weights = []
    for seed in config.SEEDS:
        output = tmp_path / f"seed_{seed}"
        subprocess.run([sys.executable, "-m", config.TRAINING_MODULE, "train", "--smoke",
                        "--seed", str(seed), "--output-dir", str(output),
                        "--torch-num-threads", "4"],
                       cwd=repository, check=True, capture_output=True, text=True)
        summary = json.loads((output / "analysis/training_summary.json").read_text())
        assert summary["status"] == "complete" and summary["seed"] == seed
        assert summary["experiment_id"] == 31 and summary["smoke"]
        assert summary["resume_count"] == 0
        checkpoint = torch.load(output / "checkpoints/latest.pt", weights_only=False, map_location="cpu")
        assert checkpoint["run"]["seed"] == seed
        assert checkpoint["run"]["training_config"]["torch_num_threads"] == 4
        policy = torch.load(output / summary["policy_snapshot_path"], weights_only=False, map_location="cpu")
        weights.append(torch.cat([v.flatten() for v in policy["policy_state_dict"].values()]))
        rows = json.loads((output / "analysis/checkpoint_metrics.json").read_text())
        assert rows and all(row["seed"] == seed for row in rows)
        assert all(row["exploitability"] == row["nash_conv"] / 2 for row in rows)
    assert (tmp_path / "seed_1234").is_dir()
    assert all(not torch.equal(left, right) for i, left in enumerate(weights) for right in weights[i + 1:])
