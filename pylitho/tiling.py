"""Experimental periodic overlap-save approximation for vector Abbe."""
import torch
from torch.utils.checkpoint import checkpoint
from .sim.abbe.simulate import AbbeSim


def spans(length, core):
    if any(type(v) is not int or v < 1 for v in (length, core)):
        raise ValueError("length and core must be positive integers")
    return [(i, min(i+core, length)) for i in range(0, length, core)]


def tiled_abbe(mask, core, halo, *, pixel=1, sigma=.05, na=1.35,
               wavelength=193, defocus=None, chunk=1):
    """Return native-grid intensity. Outside the mask, wrap as in the full FFT."""
    if type(halo) is not int or halo < 0 or mask.ndim < 2:
        raise ValueError("Expected nonnegative halo and spatial dimensions")
    h, w = mask.shape[-2:]
    ys, xs = spans(h, core), spans(w, core)
    sim = AbbeSim(pixel=pixel, sigma=sigma, NA=na, wavelength=wavelength,
                  defocus=defocus, source_chunk=chunk)
    # Sample illumination once on the global grid, not the patch FFT grid.
    from .sim.grid import illumination
    side = core + 2*halo
    sources = tuple(torch.as_tensor(v, device=mask.device)
                    for v in illumination(h, w, pixel, sigma, na, wavelength))
    if (h, w) != (side, side):
        sources = tuple(v.double() * (side/n) for v,n in zip(sources, (h,w)))

    def patch(x, rows, cols):
        local = x[..., rows[:, None], cols]
        image = sim._vector_image(local, sources)
        return image[..., halo:halo+core, halo:halo+core].clone()

    offsets = torch.arange(-halo, core+halo, device=mask.device)
    output = []
    for top, bottom in ys:
        row = []
        for left, right in xs:
            args = mask, (offsets+top) % h, (offsets+left) % w
            if mask.requires_grad and torch.is_grad_enabled():
                part = checkpoint(patch, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                part = patch(*args)
            row.append(part[..., :bottom-top, :right-left])
        output.append(torch.cat(row, dim=-1))
    return torch.cat(output, dim=-2)
