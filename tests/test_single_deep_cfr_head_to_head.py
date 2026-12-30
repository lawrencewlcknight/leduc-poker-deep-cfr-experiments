"""Offline contract, scoring and OpenSpiel integration tests for Experiment 39."""

import base64
import io
import statistics
import subprocess
import zipfile
from itertools import product

import pytest

from experiments.leduc_poker.single_deep_cfr_head_to_head import config
from gcp.single_deep_cfr_head_to_head_batch import build_job


def test_pinned_36h_sources():
    rows = config.sources()
    assert len(rows) == 15
    assert len({r["uri"] for r in rows}) == len({r["sha256"] for r in rows}) == 15
    for e, mean in [(29, .04755), (30, .04716), (32, .05794)]:
        selected = [r for r in rows if r["experiment"] == e]
        assert set(r["seed"] for r in selected) == set(config.SEEDS)
        assert round(statistics.mean(r["exploitability"] for r in selected), 5) == mean
        assert all(r["weighting"] == ("linear" if e == 32 else "uniform") for r in selected)


def test_batch_is_single_evaluation_job():
    job = build_job("exp39-sdcfr-test")
    group, = job["taskGroups"]
    assert group["taskCount"] == 1
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    text = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    assert "--fetch --workers 3" in text and "gcloud batch jobs submit" not in text
    content = base64.b64decode(text.split("<<'SOURCE'\n")[1].split("\nSOURCE")[0])
    with zipfile.ZipFile(io.BytesIO(content)) as packed:
        assert packed.read("experiments/leduc_poker/single_deep_cfr_head_to_head/sources.json") == (
            config.SOURCE_FILE.read_bytes())
        assert not any(p.endswith(".pt") for p in packed.namelist())
    with pytest.raises(ValueError):
        build_job("exp29-original")


def test_complete_grid_matched_bootstrap_and_signs(monkeypatch):
    from experiments.leduc_poker.single_deep_cfr_head_to_head import analysis

    seeds = config.SEEDS
    effects = {29: 1, 30: 3, 32: -1}
    # Identical seed effect on both sides cancels when labels are resampled together.
    policies = {(e, s): effects[e] + 10 * seeds.index(s) for e, s in product(effects, seeds)}
    monkeypatch.setattr(analysis, "exact_seat_averaged_value",
                        lambda game, a, b: {"A_EV_seat_averaged": a-b})
    rows = analysis.play(None, policies)
    assert len(rows) == 75
    pairs, ranks = analysis.summarise(rows)
    for r in pairs:
        delta = effects[r["experiment_a"]] - effects[r["experiment_b"]]
        assert r["matched_seed_mean"] == r["a_mean_antes_per_hand"] == delta
        assert r["ci95_low"] == r["ci95_high"] == delta
        assert r["a_wins"] + r["b_wins"] + r["ties"] == 25
    assert [r["experiment"] for r in ranks] == [30, 29, 32]
    assert [r["mean_antes_per_hand"] for r in ranks] == [3, 0, -3]
    with pytest.raises(ValueError):
        analysis.summarise(rows[:-1] + [rows[0]])
    policies.popitem()
    with pytest.raises(ValueError):
        analysis.play(None, policies)


@pytest.mark.smoke
def test_reference_policy_checks_and_exact_seats(leduc_game, tmp_path):
    from open_spiel.python import policy

    from experiments.leduc_poker.single_deep_cfr_head_to_head import run

    row = next(r for r in config.sources() if r["experiment"] == 32)
    path = run.input_path(tmp_path, row)
    tabular = run.save_policy_table(leduc_game, policy.UniformRandomPolicy(leduc_game), path, row)
    row.update(size_bytes=path.stat().st_size, sha256=run.sha256(path),
               exploitability=run._exact_metrics(leduc_game, tabular)["exploitability"])
    output = tmp_path / "out"
    result = run.prepare((row, tmp_path, output, False))
    assert result["table_sha256"] == row["sha256"]
    from deep_cfr_poker.evaluation import exact_seat_averaged_value
    ev = exact_seat_averaged_value(leduc_game, tabular, tabular)
    assert ev["A_EV_as_player_0"] == pytest.approx(-ev["A_EV_as_player_1"])
    assert ev["A_EV_seat_averaged"] == pytest.approx(0)
    with pytest.raises(ValueError, match="Exploitability mismatch"):
        run.prepare(({**row, "exploitability": -1}, tmp_path, output, False))
    with pytest.raises(ValueError, match="SHA-256"):
        run.verify(path, {**row, "sha256": "a"*64})


@pytest.mark.smoke
def test_adapted_mixture_and_iteration_validation(leduc_game, tmp_path):
    from deep_cfr_poker.sd_cfr import SDCFRArchive, exact_average_policy
    from deep_cfr_poker.solver import DeepCFRSolver
    from experiments.leduc_poker.single_deep_cfr_head_to_head import run

    row = config.sources()[0]
    solver = DeepCFRSolver(leduc_game, advantage_network_layers=(8, 8),
                           policy_network_layers=(8, 8), memory_capacity=128,
                           num_iterations=2, num_traversals=2, advantage_network_train_steps=1,
                           policy_network_train_steps=1, batch_size_advantage=2,
                           batch_size_strategy=2, compute_exploitability=False)
    archive = SDCFRArchive.from_solver(solver, metadata={
        "seed": row["seed"], "experiment_id": 29, "primary_weighting": "uniform"})
    solver.solve(post_player_update_callback=archive.capture_from_solver)
    path = run.input_path(tmp_path, row)
    archive.save(path)
    uniform = exact_average_policy(leduc_game, archive, weighting="uniform")
    table = run.save_policy_table(leduc_game, uniform, tmp_path / "uniform.json", {})
    row.update(iteration=2, size_bytes=path.stat().st_size, sha256=run.sha256(path),
               exploitability=run._exact_metrics(leduc_game, table)["exploitability"])
    result = run.prepare((row, tmp_path, tmp_path / "out", False))
    assert result["exploitability"] == pytest.approx(row["exploitability"])
    with pytest.raises(ValueError, match="endpoint history"):
        run.adapted_policy(leduc_game, archive, {**row, "iteration": 3})
    with pytest.raises(ValueError, match="identity"):
        run.adapted_policy(leduc_game, archive, {**row, "experiment": 30})
