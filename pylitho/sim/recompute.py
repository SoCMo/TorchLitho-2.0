"""Checkpoint deterministic optical blocks without changing their sum."""
import torch
from torch.utils.checkpoint import checkpoint


def accumulate(intensity, spectrum, blocks, recompute):
    enabled = recompute and torch.is_grad_enabled() and spectrum.requires_grad
    total = 0
    for args in blocks:
        if enabled:
            # Explicit block inputs prevent replay from using the last loop values.
            part = checkpoint(intensity, spectrum, *args, use_reentrant=False,
                              preserve_rng_state=False)
        else:
            part = intensity(spectrum, *args)
        total = total + part
    return total
