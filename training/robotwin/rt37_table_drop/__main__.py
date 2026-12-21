"""Command line for isolated RoboTwin offline table-height experiments."""

import argparse
from pathlib import Path
from .protocol import DEPTHS, EXPERTS, TASKS


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to keep all replay checks enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "summary", help="Check and aggregate the included paired results on CPU"
    )
    run = sub.add_parser(
        "run", help="Replan one Clean training scene in a new output directory"
    )
    run.add_argument("output", type=Path)
    run.add_argument("--task", choices=TASKS, required=True)
    run.add_argument(
        "--episode", type=int, choices=range(50), metavar="0..49", required=True
    )
    run.add_argument("--drop-mm", type=int, choices=DEPTHS, required=True)
    run.add_argument("--expert", choices=EXPERTS, default="adjusted")
    run.add_argument(
        "--sim-python",
        type=Path,
        required=True,
        help="RoboTwin interpreter, separate from the data environment",
    )
    run.add_argument(
        "--controls",
        action="store_true",
        help="Also run matched original and clipped-label EE controls",
    )
    run.add_argument(
        "--capture",
        action="store_true",
        help="Rerender accepted paths and save three-view HDF5",
    )
    run.add_argument(
        "--rebuild",
        action="store_true",
        help="Capture and rebuild V3.7 annotations and training windows with SAM2",
    )
    args = cli.parse_args()
    if args.command == "summary":
        from .report import report

        report()
    else:
        from .experiment import execute

        execute(args)


if __name__ == "__main__":
    main()
