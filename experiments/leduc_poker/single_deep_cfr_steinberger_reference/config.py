"""Author recipe and explicit local recording/stopping choices for Experiment 32."""
from copy import deepcopy

EXPERIMENT_ID = 32
EXPERIMENT_NAME = "single_deep_cfr_steinberger_reference"
DEFAULT_SEED = 1234
DEFAULT_SEEDS = (1234, 2025, 31415, 27182, 16180)
DEFAULT_TRAINING_HOURS = 36.0
PAPER_URL = "https://arxiv.org/abs/1901.07621"
AUTHOR_COMMIT = "2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5"
POKERRL_COMMIT = "e02ea667061b96912e424231da071b6f20a262f7"
AUTHOR_URL = f"https://github.com/EricSteinberger/Deep-CFR/tree/{AUTHOR_COMMIT}"
POKERRL_URL = f"https://github.com/EricSteinberger/PokerRL/tree/{POKERRL_COMMIT}"
TRAINING_CONFIG = {
    "network_width": 64, "num_traversals": 1500, "advantage_train_steps": 750,
    "batch_size": 2048, "memory_capacity": 1_000_000, "learning_rate": 0.001,
    "grad_clip_norm": 10.0, "torch_num_threads": 1,
}
RECORDING_CONFIG = {
    "evaluation_interval_iterations": None,
    "checkpoint_interval_seconds": 30 * 60,
    "node_checkpoints": [100_000, 250_000, 500_000, 1_000_000, 2_000_000,
                         5_000_000, 10_000_000, 15_000_000],
    "full_checkpoint_interval_seconds": 2 * 60 * 60,
}

def build_config(*, smoke=False, torch_num_threads=None):
    config = deepcopy(TRAINING_CONFIG)
    if smoke:
        # Preserve the author topology; reduce only collection/fitting/storage.
        config.update(num_traversals=4, advantage_train_steps=2, batch_size=8, memory_capacity=64)
    if torch_num_threads is not None:
        if int(torch_num_threads) != torch_num_threads or torch_num_threads < 1:
            raise ValueError("torch_num_threads must be a positive integer")
        config["torch_num_threads"] = int(torch_num_threads)
    return config
