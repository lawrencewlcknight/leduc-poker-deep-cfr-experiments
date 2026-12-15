"""Aggregate the five completed Experiment 35 continuation summaries."""
import argparse
import json
import math
from pathlib import Path
import statistics

from . import config


def stats(values):
    if len(values) != 5 or not all(math.isfinite(x) for x in values):
        raise ValueError("Require five finite, independent seed outcomes")
    mean = statistics.mean(values)
    se = statistics.stdev(values) / math.sqrt(5)
    return {"mean": mean, "se": se, "n": 5,
            "ci95_t4": [mean-2.7764451051977987*se, mean+2.7764451051977987*se]}


def analyse(source):
    source = Path(source)
    records = []
    for seed in config.SEEDS:
        record = json.loads((source / f"seed_{seed}/analysis/continuation_summary.json").read_text())
        if (record["seed"] != seed or record["status"] != "complete"
                or record["experiment_id"] != 35 or record["parent_run_id"] != config.PARENT_RUN_ID):
            raise ValueError("Require the complete, matching five-seed continuation cohort")
        records.append(record)
    output = {"experiment_id": 35, "parent_run_id": config.PARENT_RUN_ID,
              "metric": "Exact NashConv/2 in native Leduc ante units; lower is better",
              "milestones": {str(h): stats([r["milestones"][str(h)]["exploitability"] for r in records])
                             for h in (36, 48, 60, 66, 72)},
              "seed_results": records,
              "interpretation": "Paired continuation evidence, not independent replication or proof of convergence"}
    for start in (36, 60, 66):
        changes = [r["milestones"]["72"]["exploitability"]
                   - r["milestones"][str(start)]["exploitability"] for r in records]
        output[f"change_{start}_to_72"] = {**stats(changes), "improved_seeds": sum(d < 0 for d in changes)}
    return output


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
