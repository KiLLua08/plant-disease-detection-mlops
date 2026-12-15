"""PyTorch Dataset and DataLoader construction.

Responsibility: expose the processed dataset as ``torch.utils.data.Dataset``
instances with the transforms, splits and normalization defined in
``configs/data.yaml``, plus DataLoader factories honoring the batch sizes and
worker count in ``configs/training.yaml``.

Not implemented yet (see README roadmap, phase M1).
"""
