"""Circular illumination in signed FFT bins, independent of mask precision."""
import math
import numpy as np


def bins(n):
    return (np.arange(n) + n//2) % n - n//2


def illumination(h, w, pixel, sigma, na, wavelength):
    # Measure both axes in units of the row frequency spacing.
    radius = h * pixel * na * sigma / wavelength
    y, x = bins(h), bins(w)
    y = y[np.abs(y) <= radius]
    x = x[np.abs(x) <= w * pixel * na * sigma / wavelength]
    iy, ix = np.where(y[:, None]**2 + (x * (h/w))**2 <= radius**2)
    return y[iy], x[ix]


def pupil_limit(n, pixel, na, wavelength):
    # For integer squared distances, d < r**2 iff d < ceil(r**2).
    return math.ceil((n * pixel * na / wavelength)**2)
