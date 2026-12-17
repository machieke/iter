"""Cycle 18 reuses the actual-main measurement harness without changing workloads."""

import argparse
import os
import sys
from . import cycle17_agent as harness
from . import cycle17_common as historical
from .cycle18_common import configuration, source_hashes
from .cycle18_consumer import CoreConsumer, JourneyConsumer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--profile", default="R18")
    p.add_argument("--scenario", default="ordinary")
    p.add_argument("--warm", action="store_true")
    a = p.parse_args()
    os.environ["ITER_RUNTIME_V18"] = "1"
    harness.configuration = configuration
    historical.source_hashes = source_hashes
    harness.CoreConsumer, harness.JourneyConsumer = CoreConsumer, JourneyConsumer
    result = harness.run(a.root, a.profile, a.scenario, a.warm)
    sys.exit(result["status"] != "PASS")


if __name__ == "__main__":
    main()
