# scripts/track_checkpoints.ps1
#
# Track the trained model artefacts with DVC so Git only stores
# the small .dvc pointer files instead of the large binary weights.
#
# Prerequisites:
#   git init           (repo must already be a Git repo)
#   dvc init           (run once; creates .dvc/ and .dvcignore)
#   pip install dvc    (or the extras you need: dvc[s3], dvc[gs], etc.)
#
# Usage (from the project root, in PowerShell):
#   .\scripts\track_checkpoints.ps1
#
# To push to a remote afterwards:
#   dvc remote add -d storage s3://your-bucket/plantvillage
#   dvc push

$ErrorActionPreference = "Stop"

$Checkpoint  = "models/checkpoints/resnet50_best.pt"
$OnnxExport  = "models/exported/resnet50.onnx"

Write-Host "==> Tracking model checkpoint with DVC..." -ForegroundColor Cyan
dvc add $Checkpoint

Write-Host "==> Tracking ONNX export with DVC..." -ForegroundColor Cyan
dvc add $OnnxExport

Write-Host "==> Staging .dvc pointer files and updated .gitignore entries..." -ForegroundColor Cyan
git add `
    "$Checkpoint.dvc" `
    "$OnnxExport.dvc" `
    "models/checkpoints/.gitignore" `
    "models/exported/.gitignore"

Write-Host "==> Committing pointer files..." -ForegroundColor Cyan
git commit -m "chore: track model checkpoints and ONNX export with DVC"

Write-Host ""
Write-Host "Done. The binary artefacts are now tracked by DVC." -ForegroundColor Green
Write-Host "Run 'dvc push' to upload them to your configured remote." -ForegroundColor Green
