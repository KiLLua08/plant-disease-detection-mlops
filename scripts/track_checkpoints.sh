#!/usr/bin/env bash
# scripts/track_checkpoints.sh
#
# Track the trained model artefacts with DVC so Git only stores
# the small .dvc pointer files instead of the large binary weights.
#
# Prerequisites:
#   git init           (repo must already be a Git repo)
#   dvc init           (run once; creates .dvc/ and .dvcignore)
#   pip install dvc    (or the extras you need: dvc[s3], dvc[gs], etc.)
#
# Usage (from the project root):
#   bash scripts/track_checkpoints.sh
#
# To push the data to a remote afterwards:
#   dvc remote add -d storage s3://your-bucket/plantvillage
#   dvc push

set -euo pipefail

CHECKPOINT="models/checkpoints/resnet50_best.pt"
ONNX_EXPORT="models/exported/resnet50.onnx"

echo "==> Tracking model checkpoint with DVC..."
dvc add "$CHECKPOINT"

echo "==> Tracking ONNX export with DVC..."
dvc add "$ONNX_EXPORT"

echo "==> Staging .dvc pointer files and updated .gitignore entries..."
git add \
    "${CHECKPOINT}.dvc" \
    "${ONNX_EXPORT}.dvc" \
    "models/checkpoints/.gitignore" \
    "models/exported/.gitignore"

echo "==> Committing pointer files..."
git commit -m "chore: track model checkpoints and ONNX export with DVC"

echo ""
echo "Done. The binary artefacts are now tracked by DVC."
echo "Run 'dvc push' to upload them to your configured remote."
