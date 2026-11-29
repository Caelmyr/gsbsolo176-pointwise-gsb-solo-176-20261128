#!/usr/bin/env python3
"""Command-line entry points for the domino cabinet reconstruction workflow.

Usage
-----
Reconstruction (Plate surface ledger):
    python -m platejoin.domino_cli ledger receipt.json

Repeat verification (Plate surface repeat):
    python -m platejoin.domino_cli repeat repeat.json

The ledger receipt is::

    {"tray_count": 14,
     "faces": {"t0a": 3, "t0b": 3, ...},          # every half-cell, 0..6
     "promises": [["t3a", "t3c"], ...]}            # circled adjacent pairs

The repeat receipt is::

    {"tray_count": 14,
     "original": {"faces": {...}, "promises": [...], "saved_demos": [...]},
     "observed_faces": {"t0a": 3},                 # unphotographed cells omitted
     "lift_tests": [{"tray": 0, "ends": ["t0a", "t0b"]}]}

Verdicts are ``verified`` (all compatible layouts restore every original face
and every committed demo), ``unqualified`` (every compatible layout misses
something) or ``inconclusive`` (some layouts pass, some do not).
"""
import argparse
import json
import sys

from .dominoes import solve_ledger, verify_repeat
from .values import InputError


def _load(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ledger_parser = sub.add_parser("ledger", help="Reconstruct the original cabinet")
    ledger_parser.add_argument("receipt")
    repeat_parser = sub.add_parser("repeat", help="Verify a repeat inspection")
    repeat_parser.add_argument("receipt")
    args = parser.parse_args(argv)
    try:
        payload = _load(args.receipt)
        result = solve_ledger(payload) if args.command == "ledger" else verify_repeat(payload)
    except (InputError, ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in ("restored", "verified") else 2


if __name__ == "__main__":
    sys.exit(main())
