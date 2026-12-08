"""Memory-aware batch sizing for adapter training.

Picks ``(per_device_batch_size, gradient_accumulation_steps)`` for the GPU in
use while keeping their product, the effective batch size, fixed. The config
values of a run define the effective batch size; the split between batch and
accumulation steps follows the free memory after loading the model.
"""

from __future__ import annotations

from typing import TypedDict

# (free memory threshold in GB, per-device batch, eval-batch factor)
TIERS_SHORT = [  # sequence length <= 2048
    (140, 32, 16),
    (75, 16, 8),
    (45, 8, 4),
    (35, 8, 3),
    (10, 2, 4),
]
TIERS_LONG = [  # sequence length > 2048
    (140, 8, 4),
    (75, 4, 2),
    (45, 2, 2),
    (35, 2, 2),
    (10, 1, 1),
]

FALLBACK_VRAM_GB = 40.0


class BatchConfig(TypedDict):
    batch_size: int
    gradient_accumulation_steps: int
    detected_gpu: str
    detected_vram_gb: float


def detect_vram() -> tuple[float, str]:
    """Total memory (GB) and name of the first CUDA device."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.total_memory / 1024**3, props.name
    except Exception:  # noqa: BLE001 - no usable CUDA runtime
        pass
    return FALLBACK_VRAM_GB, f"unknown (assumed {FALLBACK_VRAM_GB:.0f} GB)"


def batch_config(*, max_seq_len: int, target_effective_batch: int,
                 model_vram_gb: float = 10.0) -> BatchConfig:
    """Batch size and accumulation steps with ``bs * ga == target_effective_batch``.

    ``model_vram_gb`` is the rough memory taken by the loaded model
    (about ``0.55 * parameters_in_billions + 2`` for a 4-bit model).
    """
    vram_gb, gpu = detect_vram()
    available = max(vram_gb - model_vram_gb, 4.0)
    tiers = TIERS_LONG if max_seq_len > 2048 else TIERS_SHORT
    base = next((b for thr, b, _ in tiers if available >= thr), tiers[-1][1])
    bs = min(base, target_effective_batch)
    while bs > 1 and target_effective_batch % bs != 0:
        bs -= 1
    ga = max(1, target_effective_batch // bs)
    print(f"[batch] {gpu} ({vram_gb:.0f} GB, ~{available:.0f} GB free after model) "
          f"| bs={bs} x ga={ga} = {bs * ga} (seq_len={max_seq_len})", flush=True)
    return BatchConfig(batch_size=bs, gradient_accumulation_steps=ga,
                       detected_gpu=gpu, detected_vram_gb=vram_gb)
