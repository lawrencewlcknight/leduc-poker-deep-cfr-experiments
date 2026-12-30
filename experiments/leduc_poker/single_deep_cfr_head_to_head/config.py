"""Pinned Leduc SD-CFR inputs, shared by the evaluator and offline job builder."""

import json
import re
from itertools import product
from pathlib import Path

EXPERIMENT_ID = 39
PROJECT = "praxis-citron-391817"
REGION = "us-central1"
BUCKET = f"gs://{PROJECT}-leduc-poker-results"
BUCKET_REGION = "europe-west1"
SEEDS = (1234, 2025, 31415, 27182, 16180)
METHODS = {29: "Adapted, lower budget", 30: "Adapted, higher budget", 32: "Steinberger reference"}
SOURCE_FILE = Path(__file__).with_name("sources.json")


def sources():
    rows = json.loads(SOURCE_FILE.read_text())
    expected = set(product(METHODS, SEEDS))
    if len(rows) != len(expected) or {(r["experiment"], r["seed"]) for r in rows} != expected:
        raise ValueError("Expected exactly five distinct seeds for each of 29, 30 and 32")
    for row in rows:
        exp, seed = row["experiment"], row["seed"]
        path, _, generation = row["uri"].partition("#")
        filename = (f"policy_tables/seed_{seed}_iter_{row['iteration']}.json" if exp == 32
                    else f"seed_{seed}/seed_{seed}_sd_cfr_archive.pt")
        if (not path.startswith(f"{BUCKET}/exp{exp}-") or not path.endswith("/" + filename)
                or not generation.isdigit() or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or row["size_bytes"] <= 0 or row["iteration"] <= 0
                or not 36 * 3600 <= row["active_training_seconds"] < 37 * 3600
                or row["weighting"] != ("linear" if exp == 32 else "uniform")):
            raise ValueError(f"Invalid source for experiment {exp}, seed {seed}")
    return rows
