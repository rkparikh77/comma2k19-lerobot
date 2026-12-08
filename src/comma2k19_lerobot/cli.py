from __future__ import annotations

import argparse
import json

from . import convert


def main(argv=None):
    ap = argparse.ArgumentParser(prog="comma2k19-lerobot")
    c = ap.add_subparsers(dest="cmd", required=True).add_parser("convert", help="segment folders -> LeRobotDataset")
    c.add_argument("--src", required=True, help="folder with one sub-folder per segment (frames.npy + log.npz)")
    c.add_argument("--out", required=True, help="new folder for the LeRobotDataset")
    c.add_argument("--max-segments", type=int, default=None, help="convert only the first N segments (sorted by name)")
    c.add_argument("--seed", type=int, default=0, help="seed of the drive shuffle that decides the splits")
    a = ap.parse_args(argv)
    print(json.dumps(convert(a.src, a.out, a.max_segments, a.seed), indent=1))


if __name__ == "__main__":
    main()
