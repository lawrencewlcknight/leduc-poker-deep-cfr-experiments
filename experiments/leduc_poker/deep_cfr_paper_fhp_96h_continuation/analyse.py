"""Compare the same five learners at 72 hours, at 96 hours and after 24 extra hours."""
import argparse
import json
import math
from pathlib import Path

from experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation.analyse import stats

from . import config


def analyse(source):
    metadata = config.cohort_metadata()
    manifest = config.parent_manifest()
    records = []
    for seed in config.SEEDS:
        path = Path(source) / f"seed_{seed}/analysis/continuation_summary.json"
        record = json.loads(path.read_text())
        parent = manifest["seeds"][str(seed)]["endpoint"]
        endpoint, initial = record["endpoint"], record["milestones"]["72"]
        if (record["experiment_id"] != config.EXPERIMENT_ID or record["seed"] != seed
                or record["status"] != "complete" or record["parent_run_id"] != config.PARENT_RUN_ID
                or record["source_manifest_sha256"] != metadata["source_manifest_sha256"]
                or not record["run_id"].startswith("exp36-")
                or endpoint["seed"] != seed or endpoint["status"] != "complete" or endpoint["smoke"]
                or endpoint["requested_training_hours"] != config.target_hours(parent)
                or endpoint["resume_count"] <= parent["resume_count"]
                or endpoint["active_training_seconds"] < parent["active_training_seconds"]
                + config.ADDITIONAL_HOURS * 3600
                or not math.isclose(record["additional_active_hours"] * 3600,
                                    endpoint["active_training_seconds"] - parent["active_training_seconds"])
                or any(initial[k] != parent[k] for k in ("iteration", "nodes_touched", "exploitability"))):
            raise ValueError(f"Inconsistent Experiment 36 result for seed {seed}")
        records.append(record)
    if len({r["run_id"] for r in records}) != 1:
        raise ValueError("Results must come from the same Experiment 36 run")

    def paired(start, end):
        changes = [b - a for a, b in zip(start, end)]
        return {**stats(changes), "improved_seeds": sum(d < 0 for d in changes)}

    values = {str(h): [r["milestones"][str(h)]["exploitability"] for r in records]
              for h in config.REPORTING_HOURS}
    final = [r["endpoint"]["exploitability"] for r in records]
    result = {
        "experiment_id": config.EXPERIMENT_ID, "parent_run_id": config.PARENT_RUN_ID,
        "run_id": records[0]["run_id"], "seed_results": records,
        "metric": "Exact NashConv/2 in Leduc antes per game. Negative changes indicate improvement.",
        "milestones": {h: stats(v) for h, v in values.items()},
        "final_exploitability": stats(final),
        "change_72_to_final": paired(values["72"], final),
        "additional_active_hours": stats([r["additional_active_hours"] for r in records]),
        "additional_policy_fitting_hours": stats([r["additional_policy_fitting_hours"] for r in records]),
    }
    for start in ("72", "84", "90"):
        result[f"change_{start}_to_96"] = paired(values[start], values["96"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyse(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "seed_results"}, indent=2))


if __name__ == "__main__":
    main()
