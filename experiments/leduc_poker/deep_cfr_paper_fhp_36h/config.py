"""Explicit scientific and recording contract for Experiment 31.

This is conventional Deep CFR, not the SD-CFR experiments 29 and 30.
The paper supplies no neural Leduc result to reproduce. See README for the
necessary game adapter and the choices left unspecified by the publication.
"""

from copy import deepcopy

EXPERIMENT_ID = 31
EXPERIMENT_NAME = "deep_cfr_paper_fhp_36h"
DEFAULT_SEED = 1234
COMPARISON_SEEDS = (1234, 2025, 31415, 27182, 16180)
PAPER_URL = "https://proceedings.mlr.press/v97/brown19b/brown19b.pdf"
SUPPLEMENT_URL = "https://proceedings.mlr.press/v97/brown19b/brown19b-supp.pdf"

TRAINING_CONFIG = {
    "network_width": 256,
    "num_traversals": 10_000,
    "advantage_train_steps": 4_000,
    # The policy-fitting budget is an explicit choice, not a paper specification.
    "strategy_train_steps": 4_000,
    "batch_size": 10_000,
    "memory_capacity": 40_000_000,
    "learning_rate": 0.001,
    "grad_clip_norm": 1.0,
    "normalization_epsilon": 1e-5,
    "betting_slots_per_round": 6,
    "torch_num_threads": 8,
}

RECORDING_CONFIG = {
    "training_hours": 36.0,
    "checkpoint_interval_seconds": 30 * 60,
    "node_checkpoints": [
        100_000, 250_000, 500_000, 1_000_000, 2_000_000,
        5_000_000, 10_000_000, 15_000_000,
    ],
    "full_checkpoint_interval_seconds": 2 * 60 * 60,
}


def build_config(*, smoke=False, torch_num_threads=None):
    config = deepcopy(TRAINING_CONFIG)
    if smoke:
        config.update(network_width=8, num_traversals=4,
                      advantage_train_steps=2, strategy_train_steps=2,
                      batch_size=8, memory_capacity=64, torch_num_threads=1)
    if torch_num_threads is not None:
        if int(torch_num_threads) < 1:
            raise ValueError("torch_num_threads must be positive")
        config["torch_num_threads"] = int(torch_num_threads)
    return config
