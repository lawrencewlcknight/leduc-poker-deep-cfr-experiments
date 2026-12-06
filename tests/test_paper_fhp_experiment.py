"""Scientific output, continuation, and cross-experiment compatibility checks."""

import copy
import json

import numpy as np
import pytest
import torch
import pyspiel
from open_spiel.python.algorithms import exploitability

from deep_cfr_poker.snapshots import LoadedPolicy
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.config import build_config
from experiments.leduc_poker.deep_cfr_paper_fhp_36h.run import (
    compare_policies, load_policy_table, main, read_json, run_training,
    software_metadata, validate_resume_environment,
)


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b


def _pilot(directory, iterations, **kwargs):
    return run_training(output_dir=directory, smoke=True, training_hours=36,
                        max_iterations=iterations, checkpoint_interval_seconds=3600,
                        **kwargs)


def test_config_is_conventional_paper_recipe():
    config = build_config()
    assert config["network_width"] == 256
    assert config["num_traversals"] == 10_000
    assert config["advantage_train_steps"] == config["strategy_train_steps"] == 4_000
    assert config["batch_size"] == 10_000
    assert config["memory_capacity"] == 40_000_000
    assert config["learning_rate"] == .001 and config["grad_clip_norm"] == 1


def test_resume_checks_runtime_and_learner_source():
    saved = software_metadata()
    changed = copy.deepcopy(saved)
    changed["versions"]["torch"] = "different"
    with pytest.raises(ValueError, match="recorded torch"):
        validate_resume_environment(saved, changed)
    changed = copy.deepcopy(saved)
    changed["source_sha256"]["deep_cfr_poker/paper_fhp.py"] = "different"
    with pytest.raises(ValueError, match="source has changed"):
        validate_resume_environment(saved, changed)


def test_runner_resume_matches_uninterrupted_training(tmp_path):
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    _pilot(uninterrupted, 4)
    first = _pilot(resumed, 2)
    old_end = resumed / first["end_checkpoint_path"]
    old_bytes = old_end.read_bytes()
    result = _pilot(resumed, 4, resume=True)
    a = torch.load(uninterrupted / "checkpoints/latest.pt", weights_only=False)
    b = torch.load(resumed / "checkpoints/latest.pt", weights_only=False)
    assert_equal(a["solver"], b["solver"])
    assert result["status"] == "iteration_limit_reached"
    assert result["resume_count"] == 1 and result["iteration"] == 4
    assert old_end.read_bytes() == old_bytes
    assert not (resumed / "checkpoints/end_36h.pt").exists()
    rows = read_json(resumed / "analysis/checkpoint_metrics.json")
    assert len({row["iteration"] for row in rows}) == len(rows)
    assert all(row["exploitability"] == row["nash_conv"] / 2 for row in rows)
    assert rows[-1]["nodes_touched"] == b["solver"]["nodes_touched"]
    assert rows[-1]["total_training_seconds"] >= rows[-1]["active_training_seconds"]


def test_policy_exports_work_with_existing_snapshot_loader_and_exact_crossplay(tmp_path):
    result = _pilot(tmp_path / "run", 2)
    game = pyspiel.load_game("leduc_poker")
    snapshot = tmp_path / "run" / result["policy_snapshot_path"]
    table_path = tmp_path / "run" / result["policy_table_path"]
    table = load_policy_table(table_path, game)
    loaded = LoadedPolicy(game, snapshot)
    assert loaded.seed == "1234" and loaded.checkpoint_iteration == 2
    assert exploitability.nash_conv(game, loaded) == pytest.approx(result["nash_conv"], abs=1e-7)
    comparison = compare_policies(candidate=table_path, opponents=[snapshot],
                                 output=tmp_path / "comparison.json")
    assert comparison["comparisons"][0]["A_EV_seat_averaged"] == pytest.approx(0, abs=1e-7)
    # The table is comprehensive and independently reloadable without model files.
    assert len(table.state_lookup) == 936
    payload = read_json(table_path)
    payload["policy"].pop(next(iter(payload["policy"])))
    invalid = tmp_path / "missing.json"
    invalid.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="exactly"):
        load_policy_table(invalid, game)


def test_small_time_budget_finishes_and_retains_resumable_end_state(tmp_path):
    result = run_training(output_dir=tmp_path, smoke=True, training_hours=1e-12)
    assert result["status"] == "complete"
    assert result["active_training_seconds"] >= 1e-12 * 3600
    assert result["iteration"] == 1
    assert (tmp_path / "checkpoints/end_1e-12h.pt").exists()
    metadata = read_json(tmp_path / "experiment_metadata.json")
    assert metadata["completed_seeds"] == [1234]
    assert "network_parameter_count" in metadata["fidelity"]
    assert (tmp_path / "checkpoint_curves.csv").is_file()
    assert (tmp_path / "multiseed_curves.npz").is_file()
    with pytest.raises(FileExistsError):
        run_training(output_dir=tmp_path, smoke=True)
    with pytest.raises(ValueError, match="seed and learning"):
        run_training(output_dir=tmp_path, smoke=True, seed=2025, resume=True)


def test_cli_smoke_produces_expected_metadata_and_log(tmp_path):
    main(["train", "--run-dir", str(tmp_path / "smoke"), "--smoke", "--seeds", "1234"])
    assert (tmp_path / "smoke/experiment.log").is_file()
    result = read_json(tmp_path / "smoke/analysis/training_summary.json")
    assert result["smoke"] and result["status"] == "complete"
    assert result["requested_training_hours"] == 0.00001
