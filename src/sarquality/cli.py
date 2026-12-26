from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sarquality", description="Check a radar image against surveyed reflectors")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("download", "save the part of the image with the reflectors"), ("measure", "write the tables")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--survey", type=Path, default=Path("survey/rosamond.csv"))
        p.add_argument("--part", type=Path, default=Path("data/rosamond.npz"))
        if name == "measure":
            p.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if args.command == "download":
        from . import reflectors, scene

        field = reflectors.load(args.survey, datetime.now(timezone.utc))
        info = scene.download(args.part, [(r.lon, r.lat, r.height) for r in field])
        print(f"{args.part}: rows from {info['row0']}, columns from {info['col0']}")
    else:
        from . import report

        for key, value in report.measure(args.part, args.survey, args.results).items():
            print(f"{key:34s} {value}")
