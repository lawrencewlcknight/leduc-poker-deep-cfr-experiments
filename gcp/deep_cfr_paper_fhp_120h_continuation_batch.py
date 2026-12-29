#!/usr/bin/env python3
"""Prepare Experiment 38 from five Experiment 36 endpoints with 24 extra active hours each."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.leduc_poker.deep_cfr_paper_fhp_120h_continuation import config
from gcp import deep_cfr_paper_fhp_72h_continuation_batch as continuation


def build_job(args):
    return continuation.build_job(args, stage=config)


def make_parser():
    return continuation.make_parser(__doc__)


def main(argv=None):
    continuation.main(argv, stage=config, description=__doc__)


if __name__ == "__main__":
    main()
