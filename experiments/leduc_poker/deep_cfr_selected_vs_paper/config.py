"""Fixed trained policies for Experiment 40. No solver settings change here."""

import json
import math
import re
from itertools import product
from pathlib import Path

EXPERIMENT_ID = 40
SEEDS = (1234, 2025, 31415, 27182, 16180)
BUCKET = "gs://praxis-citron-391817-leduc-poker-results"
SELECTED = 37
PAPER = 38
RUNS = {
    SELECTED: "exp37-selected60h-20261227-225651/train",
    PAPER: "exp38-paper-fhp120h-20261229-185324",
}
HOURS = {SELECTED: 48, PAPER: 120}
SOURCE_FILE = Path(__file__).with_name("sources.json")


def sources():
    """Check the frozen GCS generations against the two training runs and clocks."""
    rows = json.loads(SOURCE_FILE.read_text())
    expected = set(product(RUNS, SEEDS))
    if len(rows) != len(expected) or {(r["experiment"], r["seed"]) for r in rows} != expected:
        raise ValueError("Expected all five seeds for each of the two configurations")
    for row in rows:
        exp, seed, iteration = row["experiment"], row["seed"], row["iteration"]
        uri, _, generation = row["uri"].partition("#")
        stem = f"seed_{seed}_iter_{iteration}"
        file = (f"snapshots/{stem}_snapshot.pt" if exp == SELECTED
                else f"policy_tables/{stem}.json")
        if (uri != f"{BUCKET}/{RUNS[exp]}/seed_{seed}/{file}" or not generation.isdigit()
                or not re.fullmatch("[a-f0-9]{64}", row["sha256"]) or row["size_bytes"] <= 0
                or iteration <= 0 or row["nodes_touched"] <= 0
                or not HOURS[exp] <= row["training_hours"] < HOURS[exp] + 1
                or not math.isfinite(row["exploitability"]) or row["exploitability"] < 0):
            raise ValueError(f"Invalid source for experiment {exp}, seed {seed}")
    return rows
