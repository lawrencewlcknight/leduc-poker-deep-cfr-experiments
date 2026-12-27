"""Experiment 37. Exercise the Batch wrapper, checkpoint import and paired analysis."""
import base64
import csv
import subprocess

import pytest
import torch

from experiments.leduc_poker.deep_cfr_selected_60h_continuation import config, worker
from experiments.leduc_poker.deep_cfr_selected_60h_continuation.analyse import analyse
from gcp.deep_cfr_selected_60h_continuation_batch import build_job

RUN_ID = "exp37-test"


def script_for(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_five_workers_use_original_seed_specific_checkpoints_and_runtime(tmp_path):
    job = build_job(RUN_ID)
    policy = job["allocationPolicy"]
    assert policy["location"]["allowedLocations"] == ["regions/us-central1"]
    vm = policy["instances"][0]["policy"]
    assert vm["machineType"] == "n2-standard-4" and vm["bootDisk"]["image"] == config.BOOT_IMAGE
    group, = job["taskGroups"]
    assert group["taskCount"] == group["parallelism"] == 5 and group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 4000, "memoryMib": 16000}
    assert group["taskSpec"]["maxRunDuration"] == "129600s"
    script = script_for(job)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    setup = script[script.index('cat > "$WORK/worker.py"'):script.index("gcloud storage cp ")]
    subprocess.run(["bash", "-ec", 'WORK="$1"\n' + setup, "_", str(tmp_path)], check=True)
    for file in (config.MANIFEST, config.LOCK):
        assert (tmp_path / file.name).read_bytes() == file.read_bytes()
    contract = worker.read(tmp_path / "continuation.json")
    assert contract == config.contract(RUN_ID)
    assert contract["bucket_location"] == "europe-west1"
    manifest = config.parent_manifest()
    assert manifest["source"]["uri"] in script and manifest["source"]["sha256"] in script
    assert "--if-generation-match=0" in script and '--training-hours "$TARGET"' in script
    assert 'deep_cfr_selected_36h.run --output-dir "$OUT" --seed "$SEED" --resume' in script
    assert "--torch-threads 4" in script and "--max-blocks" not in script
    select = script.split('mkdir -p "$REPO"')[0] + 'echo "$SEED" "$TARGET" "$CHECKPOINT" "$PARENT" "$REMOTE"'
    for i, seed in enumerate((1234, 2025, 31415, 27182, 16180)):
        values = subprocess.check_output(["bash", "-c", f"BATCH_TASK_INDEX={i}\n" + select], text=True)
        record = manifest["seeds"][str(seed)]
        assert values.split() == [str(seed), str(record["endpoint"]["training_hours"] + 24),
                                  record["checkpoint"]["uri"], f"{manifest['parent_uri']}/seed_{seed}",
                                  f"{config.BUCKET}/{RUN_ID}/train/seed_{seed}"]
    assert subprocess.run(["bash", "-c", "BATCH_TASK_INDEX=5\n" + select]).returncode != 0


def test_subset_only_for_recovery():
    for seeds in ((), (1234,), (1234, 1234), (99,)):
        with pytest.raises(ValueError):
            build_job(RUN_ID, seeds=seeds)
    with pytest.raises(ValueError):
        build_job(config.PARENT_RUN_ID)
    job = build_job(RUN_ID, seeds=(2025, 16180), resume=True)
    script = script_for(job)
    assert "SEEDS=(2025 16180)" in script and "--recovery" in script
    assert job["taskGroups"][0]["taskCount"] == 2
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_import_and_recovery_validate_checkpoint_and_parent(tmp_path):
    seed = 1234
    manifest, contract = config.parent_manifest(), config.contract(RUN_ID)
    record = manifest["seeds"][str(seed)]
    end = record["endpoint"]
    common = dict(seed=seed, experiment_id=33, status="complete", smoke=False, requested_training_hours=36)
    meta = dict(common, config={"replay_buffer_type": "compact"}, provenance={"torch_threads": 4})
    worker.write(tmp_path / "experiment_metadata.json", meta)
    worker.write(tmp_path / "training_summary.json", dict(common, **end, resume_count=0))
    record["metadata_sha256"] = {p.name: worker.digest(p).hex() for p in tmp_path.glob("*.json")}
    # Exercise the production state checks with small serialised test doubles.
    buffer = dict(compact=True, size=5_000_000, capacity=5_000_000, add_calls=8_000_000)
    counts = dict(nodes_touched=end["nodes_touched"], iterations_since_policy_train=0,
                  policy_training_events=end["policy_training_events"])
    solver = dict(iteration=end["iteration"] + 1, training_state=counts,
                  strategy_buffer=buffer, advantage_buffers=[buffer, buffer],
                  rng_state=dict(python=1, torch=1, numpy=1),
                  policy_opt_state_dict={"state": 1}, advantage_opt_state_dicts=[1, 2])
    state = dict(seed=seed, completed_blocks=end["iteration"] // 50, resume_count=0,
                 rows=[end], training_seconds=end["training_hours"] * 3600)
    payload = dict(format="deep_cfr_selected_36h_v1", solver=solver, run_state=state,
                   provenance=meta["provenance"], config=meta["config"])
    checkpoint = tmp_path / "checkpoints/latest.pt"
    checkpoint.parent.mkdir()
    torch.save(payload, checkpoint)
    args = tmp_path, seed, manifest, contract
    with pytest.raises(ValueError, match="checksum"):
        worker.prepare(*args)
    record["checkpoint"].update(size=checkpoint.stat().st_size,
                                md5_base64=base64.b64encode(worker.digest(checkpoint, "md5")).decode())
    worker.prepare(*args)
    assert (tmp_path / "parent_reference/training_summary.json").is_file()
    assert not (tmp_path / "training_summary.json").exists()
    assert worker.read(tmp_path / "continuation_preflight.json")["iteration"] == end["iteration"]
    worker.prepare(*args, recovery=True)
    with pytest.raises(ValueError, match="same Experiment 37"):
        worker.prepare(tmp_path, seed, manifest, config.contract("exp37-other"), recovery=True)
    state.update(resume_count=1, training_seconds=42.1 * 3600, completed_blocks=state["completed_blocks"]+1)
    solver["iteration"] += 50
    counts["policy_training_events"] += 5
    torch.save(payload, checkpoint)
    worker.prepare(*args, recovery=True)
    assert worker.read(tmp_path / "continuation_preflight.json")["training_hours"] == pytest.approx(42.1)
    state["seed"] = 2025
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="seed"):
        worker.prepare(*args, recovery=True)
    state.update(seed=seed, training_seconds=61 * 3600)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="already reached"):
        worker.prepare(*args, recovery=True)


def synthetic_report(out, seed, manifest, contract):
    record = manifest["seeds"][str(seed)]
    end = record["endpoint"]

    def row(it, hours, loss):
        return dict(seed=seed, iteration=it, training_hours=hours, exploitability=loss,
                    nash_conv=2*loss, average_policy_value=-0.08, policy_training_events=it//10,
                    iterations_since_policy_train=it%10, nodes_touched=end["nodes_touched"]+it-end["iteration"])

    original = out / "parent_reference/checkpoint_curves.csv"
    original.parent.mkdir(parents=True)
    with original.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row(0, 0, 0)))
        writer.writeheader()
        for it in range(25, end["iteration"], 25):
            writer.writerow(row(it, 36*it/end["iteration"], 0.1))
        writer.writerow(row(end["iteration"], end["training_hours"]-1e-6, end["exploitability"]))
    record["metadata_sha256"]["checkpoint_curves.csv"] = worker.digest(original).hex()
    path = out / "checkpoint_curves.csv"
    path.write_bytes(original.read_bytes())
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row(0, 0, 0)))
        for i, h in enumerate((42, 42.1, 48, 48.1, 54, 54.1, 60, 60.1, 60.2, 60.3), 1):
            current = row(end["iteration"]+25*i, h, end["exploitability"]-i/1000)
            writer.writerow(current)
    summary = dict(current, experiment_id=33, smoke=False, status="complete", resume_count=1,
                   requested_training_hours=contract["target_hours_by_seed"][str(seed)],
                   buffer_sizes=[5_000_000]*3)
    for name in ("training_summary.json", "checkpoints/latest.json"):
        worker.write(out / name, summary)
    worker.write(out / "continuation.json", contract)
    return worker.report(out, seed, manifest, contract)


def test_paired_analysis_uses_first_fitted_policy_and_separate_final(tmp_path):
    manifest, contract = config.parent_manifest(), config.contract(RUN_ID)
    with pytest.raises(FileNotFoundError):
        analyse(tmp_path)
    for seed in config.SEEDS:
        out = tmp_path / f"seed_{seed}"
        result = synthetic_report(out, seed, manifest, contract)
        assert result["milestones"]["60"]["training_hours"] == 60.1
        assert result["additional_solver_hours"] >= 24
    aggregate = analyse(tmp_path)
    assert aggregate["milestones"]["36"]["mean"] == pytest.approx(0.0539050585081092)
    assert aggregate["change_36_to_final"]["mean"] == pytest.approx(-0.010)
    assert aggregate["change_36_to_60"]["mean"] == pytest.approx(-0.008)
    assert aggregate["change_54_to_60"]["improved_seeds"] == 5
    result["milestones"]["60"]["iterations_since_policy_train"] = 5
    worker.write(out / "analysis/continuation_summary.json", result)
    with pytest.raises(ValueError, match="Invalid policy"):
        analyse(tmp_path)
    (out / "checkpoint_curves.csv").write_text("changed")
    with pytest.raises(ValueError, match="preserved"):
        worker.report(out, seed, manifest, contract)
