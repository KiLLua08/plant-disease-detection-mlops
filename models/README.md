# Models

Model weights and exported artifacts. **No binary files are committed to Git.**

## Layout

```
models/
├── checkpoints/   # PyTorch checkpoints (*.pt), e.g. resnet50_f1-best.pt
└── exported/      # ONNX files + class_names.json consumed by the backend
```

## Conventions

- Checkpoint names: `<architecture>_<metric>-best.pt` (e.g. `resnet50_f1-best.pt`).
- Only the best checkpoint of a run is kept locally; MLflow stores run artifacts.
- `exported/` holds the ONNX model (`opset` from `configs/model.yaml`) and
  `class_names.json` (index -> class name) written during export.
- Checkpoints are versioned with DVC when needed; never with Git.