"""Training wrapper: python scripts/train.py --arch resnet50."""

from __future__ import annotations

from src.training.train import main

if __name__ == "__main__":
    raise SystemExit(main())
