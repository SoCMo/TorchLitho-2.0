"""Independent scalar imaging oracle. NumPy only, real square masks, native grid."""
from decimal import Decimal
import math
import numpy as np


def _transforms(n, backend):
    if backend == "fft":
        return np.fft.fft2, np.fft.ifft2
    if backend != "dft" or n > 256:
        raise ValueError("Use dft for n <= 256, or fft")
    j = np.arange(n)
    f = np.exp((-2j*np.pi/n) * np.outer(j, j))
    inv = f.conj().T / n
    return lambda x: f @ x @ f.T, lambda x: inv @ x @ inv.T


def _disk(n, radius, closed):
    # Compare squared radii by cross multiplication of decimal input ratios.
    numerator, denominator = radius
    bound = numerator // denominator
    for y in range(-min(n//2, bound), min((n-1)//2, bound)+1):
        for x in range(-min(n//2, bound), min((n-1)//2, bound)+1):
            delta = (x*x+y*y)*denominator**2 - numerator**2
            if delta < 0 or (closed and delta == 0):
                yield y, x


def _pupils(n, pixel, sigma, na, wavelength, focus):
    # Build translated disks by enumerating offsets from each source.
    # Do not wrap translated frequencies outside the sampled band.
    p, q = Decimal(str(pixel)).as_integer_ratio()
    a, b = Decimal(str(na)).as_integer_ratio()
    u, v = Decimal(str(wavelength)).as_integer_ratio()
    s, t = Decimal(str(sigma)).as_integer_ratio()
    top, bottom = n*p*a*v, q*b*u
    points = list(_disk(n, (top*s, bottom*t), True))
    offsets = []
    for y, x in _disk(2*n+1, (top, bottom), False):
        transverse = wavelength * math.hypot(y, x) / (pixel*n)
        longitudinal = math.sqrt(max(0., 1.44**2-transverse**2))
        phase = 2*math.pi*focus/wavelength * (1.44-longitudinal)
        offsets.append((y, x, complex(math.cos(phase), math.sin(phase))))
    for sy, sx in points:
        yield {(sy+y, sx+x): value for y,x,value in offsets
               if -(n//2) <= sy+y < (n+1)//2 and -(n//2) <= sx+x < (n+1)//2}


def _abbe(X, g, pupils, forward, inverse):
    image = np.zeros(X.shape)
    adjoint = np.zeros_like(X)
    count = 0
    for pupil in pupils:
        H = np.zeros_like(X)
        for index, value in pupil.items():
            H[index] = value
        field = inverse(X * H)
        image += field.real**2 + field.imag**2
        adjoint += H.conj() * forward(g * field)
        count += 1
    return image/count, 2*inverse(adjoint).real/count


def _hopkins(X, g, pupils, forward, inverse):
    # Explicit transmission cross coefficients on active frequency pairs.
    # No SVD, eigenvalue truncation, or coherent-mode evaluation.
    support = set()
    planes = []
    for plane in pupils:
        support.update(plane)
        if len(support) > 4096:
            raise ValueError("Explicit TCC exceeds 4096 active frequencies")
        planes.append(plane)
    coords = sorted(support)
    y, x = np.array(coords).T
    rows = [np.array([plane.get(k, 0j) for k in coords]) for plane in planes]
    N = X.size
    G = forward(g)
    spectrum = np.zeros_like(X)
    adjoint = np.zeros_like(X)
    values = X[y, x]
    # Limit scratch space without dropping any frequency pairs.
    for start in range(0, len(coords), 64):
        block = coords[start:start+64]
        T = np.zeros((len(block), len(coords)), dtype=np.complex128)
        for h in rows:
            T += np.outer(h[start:start+64], h.conj())
        T /= len(rows)
        for i, (r, c) in enumerate(block):
            # For fixed p, all differences p-q are distinct modulo n.
            diff = (r-y, c-x)
            spectrum[diff] += T[i] * values[start+i] * values.conj()
            adjoint[r,c] = np.sum(T[i].conj() * values * G[diff])
    return inverse(spectrum).real/N, 2*inverse(adjoint).real/N


def evaluate(mask, weights, *, method="abbe", backend="dft", pixel=1,
             sigma=.05, na=1.35, wavelength=193, focus=0, dose=1.):
    """Return dose-scaled intensity and d(sum(weights * intensity))/d(mask)."""
    if np.iscomplexobj(mask) or np.iscomplexobj(weights):
        raise ValueError("Real mask and weights required")
    m, g = (np.asarray(v, dtype=np.float64) for v in (mask, weights))
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not m.size or g.shape != m.shape:
        raise ValueError("Expected same-size square mask and weights")
    if not (np.isfinite(m).all() and np.isfinite(g).all() and
            all(math.isfinite(i) for i in (pixel,sigma,na,wavelength,focus,dose)) and
            pixel > 0 and 0 <= sigma <= 1 and 0 < na <= 1.44 and wavelength > 0 and dose >= 0):
        raise ValueError("Invalid values or optical parameters")
    if method not in ("abbe","hopkins"):
        raise ValueError("Expected abbe or hopkins")
    forward, inverse = _transforms(len(m), backend)
    pupils = _pupils(len(m), pixel, sigma, na, wavelength, focus)
    solve = _abbe if method == "abbe" else _hopkins
    image, gradient = solve(forward(m), g, pupils, forward, inverse)
    return dose*image, dose*gradient
