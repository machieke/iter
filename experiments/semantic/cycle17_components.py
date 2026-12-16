"""Unchanged compatible component projections on fixed exposed cohorts."""

import argparse
import os
from . import cycle16_components as previous
from .cycle17_common import ROOT, configuration, cohort


def run(output, split, arms):
    os.environ["ITER_RUNTIME_V17"] = "1"
    previous.ROOT = ROOT
    previous.cohort = cohort
    previous.configuration = configuration
    previous.run(output, split, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--split", default="development")
    p.add_argument("--arms", default="R,S")
    a = p.parse_args()
    run(a.output, a.split, a.arms)
