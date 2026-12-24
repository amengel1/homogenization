"""Run one placement at a time, retaining HCP1D receipts and paired fields."""
from argparse import ArgumentParser
import json
from pathlib import Path

from host import read
from model import Cell, LOADS
from paired_study import inputs, pair
from selection import plan


def cells(m, p):
    if m not in (2, 4) or p not in range(3 if m == 2 else 11):
        raise ValueError("Outside the paired design")
    return [Cell("ti", m, 773, r, p) for r in (.2, 1.)]


def main():
    if not __debug__:
        raise RuntimeError("Run Python without optimization")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mesh", type=int)
    parser.add_argument("placement", type=int)
    args = parser.parse_args()
    root = args.root
    expected = json.loads(json.dumps(plan(root/"provenance")))
    assert expected == read(root/"selection.json"), "Selection changed"
    if any((root/"attempts").glob("*")):
        raise RuntimeError("Preserve and review unfinished attempts before resuming")
    signature = inputs(root)
    for cell in cells(args.mesh, args.placement):
        pair(root, cell, LOADS, signature)


if __name__ == "__main__":
    main()
