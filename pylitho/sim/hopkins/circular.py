"""Compact coherent-mode decomposition for a uniform circular source."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch
from ..grid import bins, illumination, pupil_limit


def _factor(n, pixel, sigma, na, wavelength, focus):
    # Work only on frequencies reachable from the illuminated pupil.
    f = bins(n)
    sy, sx = illumination(n, n, pixel, sigma, na, wavelength)
    limit = pupil_limit(n, pixel, na, wavelength)
    axis = np.flatnonzero(np.abs(f) <= np.max(np.abs(sy)) + int(np.sqrt(limit)))
    if len(sy) * len(axis)**2 > 8_000_000:
        raise ValueError("Dense mode factorization too large; use Abbe(source_chunk=...)")
    iy, ix = np.meshgrid(axis, axis, indexing="ij")
    dist = (f[iy].ravel() - sy[:, None])**2 + (f[ix].ravel() - sx[:, None])**2
    active = (dist < limit).any(axis=0)
    indices = (iy*n + ix).ravel()[active]
    pupil = (dist[:, active] < limit).astype(np.float64)
    r = np.sqrt(dist[:, active]) / (n * pixel)
    if focus:
        opd = focus * (1.44 - np.sqrt(1.44**2 - (wavelength*r*pupil)**2))
        pupil = pupil * np.exp(2j*np.pi/wavelength*opd)
    # A = U S Vh. Unitary mixing preserves the summed field intensity.
    _, s, vh = np.linalg.svd(pupil / np.sqrt(len(sy)), full_matrices=False)
    keep = s > s[0] * max(pupil.shape) * np.finfo(float).eps
    return indices, np.ascontiguousarray(s[keep, None] * vh[keep])


def _load(params, directory):
    if directory is None:
        return _factor(*params)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([3, *params]).encode()).hexdigest()
    path = directory / (key + ".npz")
    try:
        with np.load(path, allow_pickle=False) as data:
            i, m = data["indices"], data["modes"]
            if (data["key"].item() == key and i.ndim == 1 and i.dtype.kind == "i"
                    and m.ndim == 2 and m.shape[1] == i.size and m.size
                    and i.min() >= 0 and i.max() < params[0]**2
                    and np.isfinite(m).all()):
                return i, m
    except (FileNotFoundError, ValueError, EOFError, KeyError, BadZipFile):
        pass
    i, m = _factor(*params)
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        try:
            np.savez(tmp, key=key, indices=i, modes=m)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)
    return i, m


class CircularModes:
    def __init__(self, sim, chunk, directory, compact_fft=False):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("mode_chunk must be a positive integer")
        if not 0 <= sim.sigma <= 1 or not 0 < sim.NA <= 1.44:
            raise ValueError("Expected 0 <= sigma <= 1 and 0 < NA <= 1.44")
        self.n = int(sim.canvas // sim.pixel)
        self.chunk = chunk
        self.device_cache = sim._device_cache
        self.recompute = sim.recompute
        self.multi = sim.defocus is not None
        planes = sim.defocus if self.multi else [0]
        if not isinstance(planes, (list, tuple)) or not planes:
            raise ValueError("Use a nonempty list of defocus values or None")
        self.factors = [_load((self.n, sim.pixel, sim.sigma, sim.NA,
                               sim.wavelength, d), directory) for d in planes]
        self.fft_side = self.n
        if compact_fft:
            # Field support [-r,r] gives intensity differences [-2r,2r].
            f = bins(self.n)
            radius = max(int(np.abs(f[axis]).max()) for idx,_ in self.factors
                         for axis in divmod(idx, self.n))
            self.fft_side = min(self.n, 1 << (4*radius).bit_length())

    def __call__(self, mask):
        n = self.n
        k = self.fft_side
        if mask.shape[-2:] != (n, n) or mask.ndim not in (2, 4):
            raise ValueError("Expected HW or B1HW at canvas/pixel resolution")
        if mask.ndim == 4 and mask.size(1) != 1:
            raise ValueError("Expected a single mask channel")
        spectrum = torch.fft.fft2(mask.reshape(-1, n, n)).flatten(1)
        images = []
        def transfer(pair):
            indices, modes = pair
            idx = torch.as_tensor(indices, dtype=torch.long, device=mask.device)
            local = idx
            if k < n:
                f = bins(n)
                y, x = divmod(indices, n)
                local = torch.as_tensor((f[y] % k)*k + f[x] % k,
                                        dtype=torch.long, device=mask.device)
            return (idx, local,
                    torch.as_tensor(modes, device=mask.device, dtype=spectrum.dtype))

        # Factors are fixed by the simulator constructor, one pair per focus plane.
        if self.device_cache is None or not mask.is_cuda:
            planes = map(transfer, self.factors)
        else:
            planes = self.device_cache.get(mask, spectrum.dtype,
                                           lambda: tuple(map(transfer, self.factors)))
        for idx, local, groups in planes:
            values = spectrum[:, idx]
            def intensity(v, group, indices):
                filtered = v.new_zeros(len(v), len(group), k*k)
                filtered[:, :, indices] = v[:, None, :] * group
                field = torch.fft.ifft2(filtered.view(len(v), -1, k, k))
                return field.abs().square().sum(1)

            from ..recompute import accumulate
            blocks = ((group, local) for group in groups.split(self.chunk))
            image = accumulate(intensity, values, blocks, self.recompute)
            if k < n:
                # One full-grid inverse FFT after summing all modes. Compensate
                # for both field normalization and intensity interpolation.
                freq = (torch.arange(k, device=mask.device) + k//2) % k - k//2
                padded = spectrum.new_zeros(len(values), n, n)
                padded[:, freq[:, None], freq] = torch.fft.fft2(image) * (k/n)**2
                image = torch.fft.ifft2(padded).real
            images.append(image)
        out = torch.stack(images, dim=1)
        if mask.ndim == 2:
            return out[0] if self.multi else out[0, 0]
        return out
