"""Build the train/val/test split manifest from data/raw/PlantVillage."""

from __future__ import annotations

import argparse
import json
import logging

from src.data.preprocessing import DatasetError, write_processed_dataset
from src.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Create stratified PlantVillage splits")
    parser.add_argument("--no-validate", action="store_true", help="Skip decoding every image")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        manifest = write_processed_dataset(load_config("data"), validate=not args.no_validate)
    except (DatasetError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(
        json.dumps({"num_classes": manifest["num_classes"], "counts": manifest["counts"]}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
