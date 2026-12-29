"""Experiments 36 and 38 each add a full day of active training to the saved learners."""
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
from experiments.leduc_poker.deep_cfr_paper_fhp_120h_continuation import config as config38
from experiments.leduc_poker.deep_cfr_paper_fhp_120h_continuation.analyse import analyse as analyse38
from gcp import deep_cfr_paper_fhp_96h_continuation_batch as batch
from gcp import deep_cfr_paper_fhp_120h_continuation_batch as batch38

ROOT = Path(__file__).resolve().parents[1]


def job_for(generator, *extra):
    run_id = f"exp{generator.config.EXPERIMENT_ID}-test"
    args = generator.make_parser().parse_args(["--run-id", run_id, "--output", "job.json", *extra])
    return generator.build_job(args)


@pytest.mark.parametrize("generator", [batch, batch38])
@pytest.mark.parametrize("seeds", [config.SEEDS, (16180, 1234)])
def test_each_batch_task_uses_its_own_original_time_and_source(generator, seeds, tmp_path):
    stage = generator.config
    extra = [] if seeds == stage.SEEDS else ["--resume", "--seeds", "16180,1234"]
    job = job_for(generator, *extra)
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
    assert cohort == stage.cohort_metadata()
    assert cohort["project"] == "praxis-citron-391817"
    assert cohort["output_bucket"] == "gs://praxis-citron-391817-leduc-poker-results"
    assert cohort["output_bucket_location"] == "europe-west1"
    assert worker.digest(tmp_path / "parent_manifest.json").hex() == cohort["source_manifest_sha256"]
    assert worker.digest(tmp_path / "reference_environment_requirements.txt").hex() == config.parent.REFERENCE_ENVIRONMENT_SHA256
    selection = script.split("mkdir -p", 1)[0]
    for index, seed in enumerate(seeds):
        probe = selection + 'echo "$SEED" "${TARGETS[$TASK_INDEX]}" "$PARENT_SEED" "$REMOTE_TASK"'
        result = subprocess.run(["bash", "-c", f"BATCH_TASK_INDEX={index}\n" + probe],
                                capture_output=True, text=True, check=True)
        actual_seed, target, source, dest = result.stdout.split()
        record = stage.parent_manifest()["seeds"][str(seed)]
        assert int(actual_seed) == seed
        assert float(target) * 3600 - record["endpoint"]["active_training_seconds"] == pytest.approx(86400, abs=1e-6)
        assert source == f"{stage.parent.BUCKET_ROOT}/{stage.PARENT_RUN_ID}/seed_{seed}"
        assert dest == f"{stage.parent.BUCKET_ROOT}/exp{stage.EXPERIMENT_ID}-test/seed_{seed}"
        uri = subprocess.check_output([sys.executable, str(tmp_path / "worker.py"), "checkpoint-uri",
                                       "--manifest", str(tmp_path / "parent_manifest.json"),
                                       "--seed", str(seed)], text=True).strip()
        assert uri == source + "/checkpoints/latest.pt#" + record["checkpoint"]["generation"]


@pytest.mark.parametrize("generator", [batch, batch38])
@pytest.mark.parametrize("extra", [("--run-id", config.PARENT_RUN_ID), ("--seeds", "1234"),
                                   ("--resume", "--seeds", "1234,1234"), ("--resume", "--seeds", "999")])
def test_wrong_source_or_partial_initial_launch_is_rejected(generator, extra):
    with pytest.raises((ValueError, SystemExit)):
        job_for(generator, *extra)


def write_curve(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parent_fixture(folder, seed, manifest, stage=config):
    record = manifest["seeds"][str(seed)]
    parent = record["endpoint"]
    cohort = stage.cohort_metadata()
    state = {"seed": seed, "resume_count": parent["resume_count"], "smoke": False,
             "requested_training_hours": parent.get("requested_training_hours", 72),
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
    if stage == config38:
        (folder / "parent_reference/parent_reference").mkdir()
        (folder / "parent_reference/parent_reference/resource_usage.txt").write_text("earliest stage")
        rows.insert(-1, dict(rows[-1], iteration=130, nodes_touched=60000000, training_hours=72.5))
        if seed == 2025:
            # The first 96-hour evaluation was one iteration before the saved parent.
            rows.insert(-1, dict(rows[-1], iteration=183, nodes_touched=80224187,
                                 training_hours=96.38128894719914, exploitability=.0769519394848307,
                                 nash_conv=.1539038789696614))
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


def test_exp38_uses_the_full_parent_budget_and_keeps_both_comparisons(tmp_path):
    manifest, cohort = config38.parent_manifest(), config38.cohort_metadata()
    assert manifest["parent_run_id"] == "exp36-paper-fhp96h-20261227-225651"
    for seed in config38.SEEDS:
        folder = tmp_path / f"seed_{seed}"
        parent = manifest["seeds"][str(seed)]["endpoint"]
        payload, rows = parent_fixture(folder, seed, manifest, config38)
        payload["run"]["requested_training_hours"] = 96
        with pytest.raises(ValueError, match="training budget"):
            worker.validate_state(payload, seed, cohort, parent, fresh=True)
        wrong = dict(cohort, target_hours_by_seed={str(seed): 120.0})
        with pytest.raises(ValueError, match="full extension"):
            worker.prepare(folder, seed, "exp38-test", wrong, manifest)
        worker.prepare(folder, seed, "exp38-test", cohort, manifest)
        assert (folder / "checkpoints/end_96h.pt").is_file()
        assert (folder / "parent_reference/parent_reference/parent_reference/resource_usage.txt").is_file()
        assert not (folder / "analysis/continuation_summary.json").exists()
        target = config38.target_hours(parent)
        for h, value in ((102.2, .074), (108.3, .071), (114.1, .07), (120.01, .066), (target+.05, .069)):
            rows.append(dict(rows[-1], iteration=rows[-1]["iteration"]+1, nodes_touched=rows[-1]["nodes_touched"]+1,
                             training_hours=h, exploitability=value, nash_conv=2*value))
        write_curve(folder / "checkpoint_curves.csv", rows)
        summary = dict(rows[-1], status="complete", smoke=False, resume_count=3,
                       requested_training_hours=target, active_training_seconds=rows[-1]["training_hours"]*3600,
                       policy_fitting_seconds=parent["policy_fitting_seconds"]+12*3600)
        worker.write_json(folder / "analysis/training_summary.json", summary)
        result = worker.report(folder, seed, manifest)
        if seed == 2025:
            assert result["parent_endpoint"]["iteration"] == 184
            assert result["milestones"]["96"]["iteration"] == 183
    results = analyse38(tmp_path)
    assert results["additional_active_hours"]["mean"] == pytest.approx(24.05)
    assert results["change_96_to_120"]["mean"] == pytest.approx(.066 - .07132263077)
    assert results["change_parent_to_final"]["mean"] == pytest.approx(.069 - .07208280495)
    assert results["change_114_to_120"]["improved_seeds"] == 5
    path = folder / "analysis/continuation_summary.json"
    worker.write_json(path, dict(result, run_id="exp38-another"))
    with pytest.raises(ValueError, match="same Experiment 38"):
        analyse38(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        analyse38(tmp_path)


@pytest.mark.smoke
def test_original_trainer_can_resume_three_times_and_preserve_solver_state(tmp_path):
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
shutil.copytree('third', 'fourth')
summary = train('fourth', 120.5, 5, True)
assert summary['resume_count'] == 3
assert [s['target_training_hours'] for s in load('fourth')['run']['sessions']] == [36, 72, 96.1, 120.5]
baseline = train('uninterrupted', 120.5, 5)
assert summary['nodes_touched'] == baseline['nodes_touched']
assert summary['exploitability'] == baseline['exploitability']
for a, b in zip(load('fourth')['solver']['advantage_networks'], load('uninterrupted')['solver']['advantage_networks']):
    assert all(torch.equal(a[k], b[k]) for k in a)
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
