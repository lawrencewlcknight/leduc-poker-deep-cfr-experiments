"""Compare Experiment 36 and 38 endpoints and their 96- and 120-hour milestones."""
from experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation import analyse as continuation

from . import config


def analyse(source):
    return continuation.analyse(source, stage=config)


def main():
    continuation.main(stage=config, description=__doc__)


if __name__ == "__main__":
    main()
