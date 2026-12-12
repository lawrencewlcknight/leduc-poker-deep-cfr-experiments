"""Training-sequence, full-resume and cloud-isolation contracts for Exp. 33."""
import copy
import importlib.util
from pathlib import Path
import subprocess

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
    else:
        assert a == b


def test_configuration_retains_selected_training_choices():
    expected = {**DEFAULT_CONFIG, **FINAL_CANDIDATE_VARIANTS[1]}
    actual = build_config()
    for key in expected:
        if key not in {"ablation_variants", "num_iterations", "experiment_name"}:
            assert actual[key] == expected[key], key
    assert actual["num_iterations"] == 50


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
