# Models

Model weights and exported artifacts. **No binary files are committed to Git.**

## Layout

```
models/
├── checkpoints/   # PyTorch checkpoints (*.pt) + history/summary JSON
├── exported/      # ONNX model, class_names.json, export_report.json
└── evaluation/    # results.json, per_class_metrics.csv, plots
```

## Conventions

- Checkpoint names: `<architecture>_best.pt` and `<architecture>_last.pt`
  (e.g. `resnet50_best.pt`, `resnet50_last.pt`).
- `*_best.pt` contains: `model_state`, `architecture`, `class_names`,
  `image_size`, normalisation constants, the training configs, the epoch, the
  validation metrics and the history.
- `*_last.pt` adds the optimizer state so training can resume with `--resume`.
- `exported/class_names.json` is written during ONNX export and consumed by the
  API; `export_report.json` records opset, parity and file size.
- Grad-CAM needs the PyTorch checkpoint; ONNX is used for prediction only.
- Checkpoints can be versioned with DVC (`dvc add models/checkpoints`) when they
  need to be shared; never with Git.
