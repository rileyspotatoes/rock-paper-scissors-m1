"""Analyze a four-hand RPS-1 Stage 1 image and print advice for Player 1.

No pygame — uses the same path as the project notebook (advisor.HandReader).

Example:
  python analyze_image.py sample_images/sample_1.jpg
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from advisor import BOTH, PRETRAINED, TRAINED, HandReader, Reading, advise, load_image
from players import LIVE, MIRROR, POV

AUTO = "auto"
LAYOUT_TRY_ORDER = (POV, LIVE, MIRROR)


def read_image(reader: HandReader, image, detector: str, layout: str) -> tuple[Reading, str | None]:
    """Pick a camera layout automatically unless the caller forces one."""
    if layout != AUTO:
        return reader.read(image, layout, detector), layout

    last: Reading | None = None
    for candidate in LAYOUT_TRY_ORDER:
        reading = reader.read(image, candidate, detector)
        last = reading
        if reading.table is not None:
            return reading, candidate
    return last or reader.read(image, POV, detector), None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect four hands in an image, assign players, and print optimal RPS-1 keep advice.",
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to a .jpg or .png showing four Stage 1 hands",
    )
    optional = parser.add_argument_group("optional")
    optional.add_argument(
        "--layout",
        "-l",
        default=AUTO,
        choices=(AUTO, POV, LIVE, MIRROR),
        help=argparse.SUPPRESS,
    )
    optional.add_argument(
        "--detector",
        "-d",
        default=BOTH,
        choices=(TRAINED, PRETRAINED, BOTH),
        help=argparse.SUPPRESS,
    )
    optional.add_argument(
        "--seed",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    optional.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 1

    rng = random.Random(args.seed) if args.seed is not None else random

    try:
        image = load_image(args.image)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    reader = HandReader()
    reading, layout_used = read_image(reader, image, args.detector, args.layout)
    if args.verbose and layout_used:
        print(f"(layout: {layout_used})", file=sys.stderr)
    if reading.table is None:
        print("Could not read a valid four-hand game state.")
        if reading.problem:
            print(reading.problem)
        return 1

    p1, p2 = reading.table.p1, reading.table.p2
    print("Player 1 (left, right):", p1)
    print("Player 2 (left, right):", p2)

    advice = advise(p1, p2, rng=rng)
    print()
    print("Optimal mixed strategy:")
    print(advice.summary)
    print()
    print(f"Recommended: retain {advice.keep.upper()} hand, withdraw {advice.drop.upper()} hand")
    for note in advice.notes:
        print(f"  - {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())