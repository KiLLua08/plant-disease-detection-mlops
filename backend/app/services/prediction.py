"""Inference service.

Responsibility: load the exported ONNX model once at startup, preprocess the
uploaded image exactly as during training (``configs/data.yaml``) and return
the top-k classes with confidence scores via ONNX Runtime.

Not implemented yet (see README roadmap, phase M6).
"""
