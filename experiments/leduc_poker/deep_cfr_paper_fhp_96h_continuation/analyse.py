"""Compare the same five learners at 72 hours, at 96 hours and after 24 extra hours."""
import argparse
import json
import math
from pathlib import Path

from experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation.analyse import stats

from . import config


def analyse(source, *, stage=config):
    """Compare scheduled endpoints separately from the common time milestones."""
    metadata = stage.cohort_metadata()
    manifest = stage.parent_manifest()
    start, stop = metadata["parent_training_hours"], stage.TRAINING_HOURS
    experiment = stage.EXPERIMENT_ID
    records = []
    for seed in stage.SEEDS:
        path = Path(source) / f"seed_{seed}/analysis/continuation_summary.json"
        record = json.loads(path.read_text())
        parent = manifest["seeds"][str(seed)]["endpoint"]
        endpoint = record["endpoint"]
        # The 72-hour parent had a shared budget. Later parents had seed-specific targets.
        initial = (record["parent_endpoint"] if "requested_training_hours" in parent
                   else record["milestones"][str(start)])
        if (record["experiment_id"] != experiment or record["seed"] != seed
                or record["status"] != "complete" or record["parent_run_id"] != stage.PARENT_RUN_ID
                or record["source_manifest_sha256"] != metadata["source_manifest_sha256"]
                or not record["run_id"].startswith(f"exp{experiment}-")
                or endpoint["seed"] != seed or endpoint["status"] != "complete" or endpoint["smoke"]
                or endpoint["requested_training_hours"] != stage.target_hours(parent)
                or endpoint["resume_count"] <= parent["resume_count"]
                or endpoint["active_training_seconds"] < parent["active_training_seconds"]
                + stage.ADDITIONAL_HOURS * 3600
                or not math.isclose(initial["training_hours"] * 3600, parent["active_training_seconds"])
                or not math.isclose(endpoint["training_hours"] * 3600, endpoint["active_training_seconds"])
                or not math.isclose(record["additional_active_hours"] * 3600,
                                    endpoint["active_training_seconds"] - parent["active_training_seconds"])
                or not math.isclose(record["additional_policy_fitting_hours"] * 3600,
                                    endpoint["policy_fitting_seconds"] - parent["policy_fitting_seconds"])
                or any(initial[k] != parent[k] for k in ("iteration", "nodes_touched", "exploitability"))):
            raise ValueError(f"Inconsistent Experiment {experiment} result for seed {seed}")
        records.append(record)
    if len({r["run_id"] for r in records}) != 1:
        raise ValueError(f"Results must come from the same Experiment {experiment} run")

    def paired(start, end):
        changes = [b - a for a, b in zip(start, end)]
        return {**stats(changes), "improved_seeds": sum(d < 0 for d in changes)}

    values = {str(h): [r["milestones"][str(h)]["exploitability"] for r in records]
              for h in stage.REPORTING_HOURS}
    final = [r["endpoint"]["exploitability"] for r in records]
    result = {
        "experiment_id": experiment, "parent_run_id": stage.PARENT_RUN_ID,
        "run_id": records[0]["run_id"], "seed_results": records,
        "metric": "Exact NashConv/2 in Leduc antes per game. Negative changes indicate improvement.",
        "milestones": {h: stats(v) for h, v in values.items()},
        "final_exploitability": stats(final),
        "additional_active_hours": stats([r["additional_active_hours"] for r in records]),
        "additional_policy_fitting_hours": stats([r["additional_policy_fitting_hours"] for r in records]),
    }
    if "parent_endpoint" in records[0]:
        saved = [r["parent_endpoint"]["exploitability"] for r in records]
        result["parent_exploitability"] = stats(saved)
        result["change_parent_to_final"] = paired(saved, final)
    else:
        result[f"change_{start}_to_final"] = paired(values[str(start)], final)
    for hour in (start, stop - 12, stop - 6):
        result[f"change_{hour}_to_{stop}"] = paired(values[str(hour)], values[str(stop)])
    return result


def main(*, stage=config, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyse(args.source, stage=stage)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "seed_results"}, indent=2))


if __name__ == "__main__":
    main()
