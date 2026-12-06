"""Cloud job contracts; tests never submit jobs or invoke cloud tools."""

from __future__ import annotations

import argparse
import subprocess

import pytest

from gcp.deep_cfr_paper_fhp_36h_batch import build_job, make_parser, parse_seeds


def arguments(*extra):
    return make_parser().parse_args([
        "--output", "job.json", "--repo-ref", "a" * 40,
        "--run-id", "exp31-test", "--bucket-root", "gs://example/experiments",
        "--service-account", "batch@example.iam.gserviceaccount.com", *extra,
    ])


def test_default_is_one_high_memory_cpu_vm_and_has_no_retry():
    job = build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 8000, "memoryMib": 60000}
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "345600s"
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-highmem-8"
    assert policy["provisioningModel"] == "STANDARD"
    assert policy["bootDisk"]["sizeGb"] == 200


def test_full_commit_required_and_invalid_budgets_rejected():
    for flags in (
        ("--repo-ref", "main"), ("--repo-ref", "a" * 7),
        ("--training-hours", "nan"), ("--training-hours", "0"),
        ("--max-wall-hours", "36"), ("--max-wall-hours", "inf"),
        ("--parallelism", "0"), ("--max-iterations", "0"),
        ("--bucket-root", "https://example.com"), ("--run-id", "../other"),
        ("--kind", "smoke", "--resume"),
    ):
        with pytest.raises(ValueError):
            build_job(arguments(*flags))


@pytest.mark.parametrize("value", ["", "1234,1234", "1,word", "-1", "4294967296"])
def test_invalid_seed_lists_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_seeds(value)


def test_multiple_seeds_are_independent_tasks_with_bounded_parallelism():
    job = build_job(arguments("--seeds", "1234,2025,31415", "--parallelism", "2"))
    group = job["taskGroups"][0]
    assert group["taskCount"] == 3
    assert group["parallelism"] == 2
    assert "SEEDS=(1234 2025 31415)" in group["taskSpec"]["runnables"][0]["script"]["text"]


def test_resume_uses_saved_dependency_lock_and_freezes_before_training():
    script = build_job(arguments("--resume"))["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    resume_branch = script.split("if [[ 1 = 1 ]]; then", 1)[1].split("\nelse\n", 1)[0]
    assert 'test -s "$OUTPUT_DIR/environment_requirements.txt"' in resume_branch
    assert '-r "$OUTPUT_DIR/environment_requirements.txt"' in resume_branch
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in resume_branch
    assert "requirements.txt" not in resume_branch.replace("environment_requirements.txt", "")
    assert resume_branch.index("gcloud storage rsync") < resume_branch.index("pip install")
    assert '--no-deps -e "$REPOSITORY"' in script
    freeze_position = script.index("pip freeze --exclude-editable")
    assert freeze_position < script.index("publish_on_exit() {")
    assert script.count("pip freeze") == 1
    fresh_script = build_job(arguments())["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    assert 'pip freeze --exclude-editable > "$OUTPUT_DIR/environment_requirements.txt"' in fresh_script


@pytest.mark.parametrize("extra", [(), ("--resume", "--training-hours", "72"),
                                  ("--kind", "smoke"), ("--max-iterations", "1")])
def test_generated_bash_is_valid_and_carries_runner_contract(extra):
    job = build_job(arguments(*extra))
    script = job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert '--sync-uri "$REMOTE_TASK"' in script
    assert "--torch-num-threads 8" in script
    assert 'test -f "$OUTPUT_DIR/checkpoints/latest.pt"' in script
    assert "--if-generation-match=0" in script
    assert 'exit "$training_exit"' in script
    assert 'exit "$upload_exit"' in script
    assert "|| true" not in script
    assert "gcloud batch jobs submit" not in script
    if "--resume" in extra:
        assert "--training-hours 72.0" in script
        assert '--sync-uri "$REMOTE_TASK" --resume' in script
    if "--kind" in extra:
        assert '--sync-uri "$REMOTE_TASK" --smoke' in script
        assert "--training-hours 1e-05" in script
        assert "--training-hours 36.0" not in script
    if "--max-iterations" in extra:
        assert '--sync-uri "$REMOTE_TASK" --max-iterations 1' in script


@pytest.mark.parametrize("training_status,upload_status,expected", [(0, 0, 0), (0, 9, 9),
                                                                  (7, 0, 7), (7, 9, 7)])
def test_exit_trap_preserves_training_and_upload_failures(tmp_path, training_status,
                                                         upload_status, expected):
    script = build_job(arguments())["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    trap_body = script[script.index("publish_on_exit() {"):]
    trap_body = trap_body[:trap_body.index("\npython -m experiments.")]
    harness = ("set -Eeuo pipefail\nOUTPUT_DIR=$1\nREMOTE_TASK=unused\n"
               f"gcloud() {{ return {upload_status}; }}\n"
               + trap_body + f"\nexit {training_status}\n")
    result = subprocess.run(["bash", "-c", harness, "trap-test", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == expected, result.stderr
