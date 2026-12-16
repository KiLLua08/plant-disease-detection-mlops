"""Dataset inspection CLI.

Usage::

    python -m src.data.inspect_dataset --raw-dir data/raw/PlantVillage

Prints class counts, finds images Pillow cannot decode, and (optionally) counts
exact duplicate files. It never writes into the dataset.
"""

from __future__ import annotations

import argparse
import json
import logging

from src.data.preprocessing import DatasetError, find_dataset_root, inspect_dataset


def main() -> int:
    """Run the inspection and print a JSON report."""
    parser = argparse.ArgumentParser(description="Inspect the PlantVillage dataset")
    parser.add_argument("--raw-dir", default="data/raw/PlantVillage")
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--check-duplicates", action="store_true")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        root = find_dataset_root(args.raw_dir)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        return 1

    report = inspect_dataset(
        root,
        validate=not args.no_validate,
        check_duplicates=args.check_duplicates,
    )
    payload = report.to_dict()
    print(json.dumps(payload, indent=2))
    if args.output:
        from src.utils.io import save_json

        save_json(payload, args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
