from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vis.data_loader import build_dataset, write_dataset_copy
else:
    from .data_loader import build_dataset, write_dataset_copy


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the HRPO route visualization dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the generated app dataset JSON.",
    )
    args = parser.parse_args()

    payload = build_dataset()
    output_path = write_dataset_copy(payload, args.output)
    print(output_path)


if __name__ == "__main__":
    main()
