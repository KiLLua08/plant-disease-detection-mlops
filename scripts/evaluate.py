"""Evaluation wrapper: python scripts/evaluate.py --checkpoint models/checkpoints/resnet50_best.pt."""

from __future__ import annotations

from src.training.evaluate import main

if __name__ == "__main__":
    raise SystemExit(main())
