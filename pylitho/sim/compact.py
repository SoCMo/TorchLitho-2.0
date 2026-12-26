"""Band-limited intensity synthesis for square optical grids."""
import torch


def compact_side(n, radius):
    # Interference of opposite field frequencies doubles the bandwidth.
    return min(n, 1 << (4*int(radius)).bit_length())


def restore(image, n):
    k = image.shape[-1]
    if k == n:
        return image
    # Restore signed frequencies and compensate for the two FFT grid sizes.
    freq = (torch.arange(k, device=image.device) + k//2) % k - k//2
    coefficients = torch.fft.fft2(image) * (k/n)**2
    padded = coefficients.new_zeros(*image.shape[:-2], n, n)
    padded[..., freq[:, None], freq] = coefficients
    return torch.fft.ifft2(padded).real
