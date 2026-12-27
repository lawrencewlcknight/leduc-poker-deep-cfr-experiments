"""Aggregate the five paired Experiment 33 to 37 trajectories."""
import argparse
import json
import math
import statistics
from pathlib import Path

from . import config, worker


def stats(values):
    if len(values) != len(config.SEEDS) or not all(map(math.isfinite, values)):
        raise ValueError("Expected five finite seed outcomes")
    return {"n": len(values), "mean": statistics.mean(values),
            "se": statistics.stdev(values) / math.sqrt(len(values))}


def analyse(source):
    records = [worker.read(Path(source) / f"seed_{s}/analysis/continuation_summary.json")
               for s in config.SEEDS]
    run_id = records[0]["run_id"]
    contract, manifest = config.contract(run_id), config.parent_manifest()
    for seed, result in zip(config.SEEDS, records):
        parent = manifest["seeds"][str(seed)]["endpoint"]
        end, start = result["endpoint"], result["milestones"]["36"]
        target = contract["target_hours_by_seed"][str(seed)]
        if (result["experiment_id"] != config.EXPERIMENT_ID or result["run_id"] != run_id
                or not run_id.startswith("exp37-") or result["parent_run_id"] != config.PARENT_RUN_ID
                or result["source_manifest_sha256"] != contract["source_manifest_sha256"]
                or result["seed"] != seed or result["status"] != "complete" or end["seed"] != seed
                or end["status"] != "complete" or end["smoke"] or end["resume_count"] < 1
                or end["requested_training_hours"] != target
                or not math.isfinite(end["training_hours"]) or end["training_hours"] < target
                or result["additional_solver_hours"] != end["training_hours"] - parent["training_hours"]
                or result["additional_nodes"] != end["nodes_touched"] - parent["nodes_touched"]
                or result["additional_nodes"] <= 0
                or result["change_36_to_final"] != end["exploitability"] - parent["exploitability"]
                or any(start[k] != v for k, v in parent.items())):
            raise ValueError(f"Inconsistent continuation for seed {seed}")
        for h in config.MILESTONES:
            row = result["milestones"][str(h)]
            if (row["seed"] != seed or row["iterations_since_policy_train"] != 0
                    or not h <= row["training_hours"] <= end["training_hours"]
                    or row["iteration"] > end["iteration"] or row["nash_conv"] != 2 * row["exploitability"]):
                raise ValueError(f"Invalid policy at {h} hours for seed {seed}")

    def paired(start, finish):
        changes = [b - a for a, b in zip(start, finish)]
        return {**stats(changes), "improved_seeds": sum(d < 0 for d in changes)}

    values = {str(h): [r["milestones"][str(h)]["exploitability"] for r in records]
              for h in config.MILESTONES}
    final = [r["endpoint"]["exploitability"] for r in records]
    return {
        "experiment_id": config.EXPERIMENT_ID, "run_id": run_id,
        "parent_run_id": config.PARENT_RUN_ID, "seed_results": records,
        "metric": "Exact NashConv/2 in antes per game. Negative changes indicate improvement.",
        "final_exploitability": stats(final),
        "milestones": {h: stats(v) for h, v in values.items()},
        "change_36_to_final": paired(values["36"], final),
        "change_36_to_60": paired(values["36"], values["60"]),
        "change_48_to_60": paired(values["48"], values["60"]),
        "change_54_to_60": paired(values["54"], values["60"]),
        "additional_solver_hours": stats([r["additional_solver_hours"] for r in records]),
        "additional_nodes": stats([r["additional_nodes"] for r in records]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyse(args.source)
    worker.write(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "seed_results"}, indent=2))


if __name__ == "__main__":
    main()
