"""Training-sequence, full-resume and cloud-isolation contracts for Exp. 33."""
import copy
import importlib.util
import json
import logging
from pathlib import Path
import subprocess
import threading

import numpy as np
import pytest
import pyspiel
import torch

from deep_cfr_poker.experiment_utils import make_solver
from deep_cfr_poker.seeding import set_seed
from experiments.leduc_poker.deep_cfr_final_candidate_validation.config import (
    DEFAULT_CONFIG, FINAL_CANDIDATE_VARIANTS)
from experiments.leduc_poker.deep_cfr_selected_36h.config import build_config
from experiments.leduc_poker.deep_cfr_selected_36h.run import (
    train, save_checkpoint, restore_checkpoint, provenance)
from experiments.leduc_poker.deep_cfr_selected_36h.memory import memory_monitor, memory_sample


def assert_equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b)
    else:
        assert a == b


def test_configuration_retains_selected_training_choices():
    expected = {**DEFAULT_CONFIG, **FINAL_CANDIDATE_VARIANTS[1]}
    actual = build_config()
    for key in expected:
        if key not in {"ablation_variants", "num_iterations", "experiment_name"}:
            assert actual[key] == expected[key], key
    assert actual["num_iterations"] == 50
    assert actual["replay_buffer_type"] == "compact"
    assert actual["memory_capacity"] == 5_000_000


def test_all_leduc_information_states_are_lossless_in_compact_storage():
    stack = [pyspiel.load_game("leduc_poker").new_initial_state()]
    checked = set()
    while stack:
        state = stack.pop()
        if state.is_terminal():
            continue
        if not state.is_chance_node():
            key = (state.current_player(), state.information_state_string())
            if key not in checked:
                values = np.asarray(state.information_state_tensor(), dtype=np.float64)
                np.testing.assert_array_equal(values, values.astype(np.float32).astype(np.float64))
                checked.add(key)
        stack.extend(state.child(action) for action in state.legal_actions())
    assert checked


@pytest.mark.parametrize("seed", [1234, 2025, 31415, 27182, 16180])
def test_compact_replay_preserves_python_training_exactly(seed):
    torch.set_num_threads(1)
    cfg = build_config(smoke=True)
    cfg.update(policy_network_train_every=10, evaluation_interval=25,
               num_iterations=100, replay_buffer_type="python")
    set_seed(seed)
    legacy = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    legacy.solve()
    expected = copy.deepcopy(legacy.extract_full_model(include_buffers=False))
    cfg["replay_buffer_type"] = "compact"
    set_seed(seed)
    compact = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    compact.solve()
    expected["meta"]["replay_buffer_type"] = "compact"
    assert_equal(expected, compact.extract_full_model(include_buffers=False))
    for a, b in zip((legacy._strategy_memories, *legacy._advantage_memories),
                    (compact._strategy_memories, *compact._advantage_memories)):
        assert a.add_calls == b.add_calls and len(a) == len(b)
        assert a.add_calls > a.capacity  # Exercise reservoir replacement too.
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.info_state, y.info_state)
            assert x.iteration == y.iteration
            np.testing.assert_array_equal(x[2], y[2])


def test_initial_empty_checkpoint_can_resume(tmp_path):
    cfg = build_config(smoke=True)
    set_seed(1234)
    original = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    prov = provenance()
    path = tmp_path / "initial.pt"
    save_checkpoint(path, original, {"seed": 1234}, cfg, prov)
    restored = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    restore_checkpoint(path, restored, seed=1234, config=cfg, prov=prov)
    assert_equal(original.extract_full_model(), restored.extract_full_model())


def test_memory_sample_reads_process_and_vm_fields(tmp_path):
    (tmp_path / "self").mkdir()
    (tmp_path / "self/status").write_text("Name: python\nVmRSS: 120 kB\nVmHWM: 140 kB\n")
    (tmp_path / "meminfo").write_text("MemAvailable: 400 kB\nMemTotal: 1000 kB\n")
    row = memory_sample(tmp_path)
    assert row["rss_kib"] == 120 and row["peak_rss_kib"] == 140
    assert row["vm_available_kib"] == 400 and row["vm_total_kib"] == 1000


def test_memory_monitor_flushes_during_training_and_on_exception(tmp_path, caplog):
    observed = threading.Event()
    samples = []

    def sample():
        row = {"rss_kib": len(samples) + 1}
        samples.append(row)
        if len(samples) >= 2:
            observed.set()
        return row

    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError, match="training failed"):
        with memory_monitor(tmp_path, interval=0.01, sample=sample):
            assert observed.wait(timeout=5)
            raise RuntimeError("training failed")
    saved = [json.loads(row) for row in (tmp_path / "memory_usage.jsonl").read_text().splitlines()]
    assert len(saved) >= 3 and saved == samples
    assert "memory_usage" in caplog.text


def test_blocks_and_full_resume_preserve_uninterrupted_training(tmp_path):
    torch.set_num_threads(1)
    cfg = build_config(smoke=True)
    # Test the real 10-fit/25-evaluation cadence with tiny traversal/fitting costs.
    cfg.update(policy_network_train_every=10, evaluation_interval=25, num_iterations=100)
    set_seed(1234)
    continuous = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    continuous.solve()
    expected = copy.deepcopy(continuous.extract_full_model())
    cfg["num_iterations"] = 50
    set_seed(1234)
    split = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    split.solve()
    p = tmp_path / "full.pt"
    prov = provenance()
    save_checkpoint(p, split, {"seed": 1234}, cfg, prov)
    resumed = make_solver(pyspiel.load_game("leduc_poker"), cfg)
    restore_checkpoint(p, resumed, seed=1234, config=cfg, prov=prov)
    resumed.solve()
    assert_equal(expected, resumed.extract_full_model())
    with pytest.raises(ValueError, match="seed"):
        restore_checkpoint(p, resumed, seed=2025, config=cfg, prov=prov)


def test_time_budget_and_pilot_are_distinct_and_resumable(tmp_path):
    out = tmp_path / "pilot"
    pilot = train(output_dir=out, seed=1234, smoke=True, max_blocks=1, torch_threads=1)
    assert pilot["status"] == "pilot_complete"
    assert pilot["iteration"] == 2
    final = train(output_dir=out, seed=1234, smoke=True, resume=True,
                  training_hours=pilot["training_hours"] + 1e-8, torch_threads=1)
    assert final["status"] == "complete"
    assert final["iteration"] == 4
    assert final["resume_count"] == 1
    assert final["policy_training_events"] == 2
    with pytest.raises(FileExistsError):
        train(output_dir=out, seed=1234, smoke=True, torch_threads=1)


def test_cloud_runs_five_seeds_on_five_distinct_vms():
    path = Path(__file__).resolve().parents[1] / "gcp/deep_cfr_selected_36h_batch.py"
    spec = importlib.util.spec_from_file_location("selected_batch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    job = mod.build_job(source_uri="gs://test/source.tar.gz", source_sha256="a" * 64,
                        output_uri="gs://test/new-run")
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["serviceAccount"]["email"] == (
        "leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com"
    )
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 4000, "memoryMib": 16000}
    vm = job["allocationPolicy"]["instances"][0]["policy"]
    assert vm["machineType"] == "n2-standard-4"
    assert vm["provisioningModel"] == "STANDARD"
    assert vm["bootDisk"] == {"sizeGb": 200, "type": "pd-balanced"}
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "SEEDS=(1234 2025 31415 27182 16180)" in script
    assert "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4" in script
    assert "--torch-threads 4" in script
    assert '/usr/bin/time -v -o "$OUTPUT_DIR/resource_usage.txt"' in script
    assert "--if-generation-match=0" in script
    assert "--training-hours 36.0" in script
    assert "--max-blocks" not in script
    assert group["taskSpec"]["maxRetryCount"] == 0
