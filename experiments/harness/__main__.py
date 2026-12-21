"""CLI for running a single stage. Exceptions retain their original traceback."""

import argparse
import os
from pathlib import Path

from .api import Experiment, download_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["download", "bootstrap", "pilot", "search", "retest"])
    parser.add_argument("--batch", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Snapshot path, or cache root for download",
    )
    args = parser.parse_args()
    if args.phase == "download":
        print(download_model(args.model))
        return
    if not args.batch:
        parser.error("--batch is required for experiment stages")
    run = Experiment(args.batch, args.model)
    if args.phase == "bootstrap":
        print("Frozen baseline", run.bootstrap())
    elif args.phase == "pilot":
        run.pilot(os.environ["DEEPSEEK_API_KEY"])
    elif args.phase == "search":
        run.search(os.environ["DEEPSEEK_API_KEY"])
    else:
        run.retest()


if __name__ == "__main__":
    main()
