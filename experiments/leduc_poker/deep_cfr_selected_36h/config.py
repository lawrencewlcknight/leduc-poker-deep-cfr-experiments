"""Inherit the selected configuration; extend only the stopping budget."""

from copy import deepcopy
from math import lcm

from experiments.leduc_poker.deep_cfr_final_candidate_validation.config import (
    DEFAULT_CONFIG as EXP26_CONFIG,
    DEFAULT_SEEDS,
    FINAL_CANDIDATE_VARIANTS,
)

EXPERIMENT_ID = 33
PRODUCTION_SEEDS = tuple(DEFAULT_SEEDS)


def build_config(smoke=False):
    config = deepcopy(EXP26_CONFIG)
    config.pop("ablation_variants")
    config.update(deepcopy(FINAL_CANDIDATE_VARIANTS[1]))
    config.update(experiment_name="deep_cfr_selected_36h", replay_buffer_type="python")
    if smoke:
        config.update(num_traversals=2, batch_size_advantage=4,
                      batch_size_strategy=4, memory_capacity=128,
                      advantage_network_train_steps=1, policy_network_train_steps=1,
                      policy_network_train_every=2, evaluation_interval=2)
    # Whole blocks preserve BOTH original schedules. A block ending causes no
    # extra policy fit/evaluation. Constant learning rate has no horizon scaling.
    config["num_iterations"] = lcm(config["policy_network_train_every"],
                                   config["evaluation_interval"])
    assert config["learning_rate_schedule"] == "constant"
    return config
