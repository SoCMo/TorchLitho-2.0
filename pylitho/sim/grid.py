"""Circular illumination in signed FFT bins, independent of mask precision."""
import math
from fractions import Fraction
import numpy as np


def bins(n):
    return (np.arange(n, dtype=np.int64) + n//2) % n - n//2


def _radius(n, pixel, na, wavelength):
    # Parse decimal settings only once per grid, never per pixel.
    return n * Fraction(str(pixel)) * Fraction(str(na)) / Fraction(str(wavelength))


def grid_scale(*sizes):
    scale = math.lcm(*sizes)
    if scale > 2**31 - 1:
        raise ValueError("Common frequency grid exceeds signed distance range")
    return scale


def illumination(h, w, pixel, sigma, na, wavelength):
    scale = grid_scale(h, w)
    radius = _radius(scale, pixel, na, wavelength) * Fraction(str(sigma))
    if radius < 0:
        raise ValueError("Negative illumination radius")
    y, x = bins(h), bins(w)
    dy, dx = scale // h, scale // w
    y = y[np.abs(y) <= radius // dy]
    x = x[np.abs(x) <= radius // dx]
    iy, ix = np.where((y[:, None]*dy)**2 + (x*dx)**2 <= math.floor(radius**2))
    return y[iy], x[ix]


def pupil_limit(n, pixel, na, wavelength):
    # Strict pupil boundary, in contrast to the inclusive source boundary.
    return math.ceil(_radius(n, pixel, na, wavelength)**2)
