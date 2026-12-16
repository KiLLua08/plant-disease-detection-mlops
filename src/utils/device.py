"""Device selection with CPU fallback.

The training code must run on a 4 GB GTX 1650 Ti and, unchanged, on a CPU-only
machine. Everything that needs a device goes through :func:`get_device`.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def get_device(preferred: str = "auto"):
    """Return a ``torch.device``, falling back to CPU when CUDA is unavailable.

    Args:
        preferred: ``"auto"``, ``"cuda"`` or ``"cpu"``. ``"cuda"`` silently
            falls back to CPU if no GPU is visible, so configs stay portable.
    """
    import torch

    choice = (preferred or "auto").lower()
    if choice.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if choice == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    if choice.startswith("cuda"):
        logger.warning("CUDA requested but not available; using CPU instead.")
    return torch.device("cpu")


def supports_amp(device) -> bool:
    """Return True when automatic mixed precision is worth enabling."""
    import torch

    return device.type == "cuda" and torch.cuda.is_available()


def device_info(preferred: str = "auto") -> dict[str, object]:
    """Return a JSON-serialisable description of the compute environment."""
    import torch

    device = get_device(preferred)
    info: dict[str, object] = {
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "amp_supported": supports_amp(device),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_total_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        )
    return info
