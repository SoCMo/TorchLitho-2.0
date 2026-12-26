"""Compose the Abbe forward with ordinary PyTorch operations for exact VJPs."""
from .simulate import AbbeSim
import torch


class AbbeFunc:
    @staticmethod
    def apply(mask, pixel, sigma=0.05, NA=1.35, wavelength=193,
              defocus=None, par=False, batch=False, source_chunk=None, recompute=False, device_cache=None, compact_fft=False):
        # Preserve the existing call site and forward layout. Autograd must
        # propagate spatial weights through each optical operator separately.
        def simulate(plane):
            return AbbeSim(pixel=pixel, sigma=sigma, NA=NA,
                           wavelength=wavelength, defocus=plane,
                           batch=batch, par=par, source_chunk=source_chunk,
                           recompute=recompute, device_cache=device_cache,
                           compact_fft=compact_fft)(mask)

        if not isinstance(defocus, (tuple, list)):
            return simulate(defocus)
        if source_chunk is not None and mask.ndim in (2, 4):
            if mask.ndim == 4:
                if mask.size(1) != 1:
                    raise ValueError("Expected a single mask channel")
                mask = mask[:, 0]
            return torch.stack([simulate(d) for d in defocus], dim=-3)
        if not batch and mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        elif batch and mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        return torch.stack([simulate(d) for d in defocus], dim=1 if batch else 0)
