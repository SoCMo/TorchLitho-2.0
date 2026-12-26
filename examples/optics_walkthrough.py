"""Run from the repository root with python -m examples.optics_walkthrough."""
import argparse
from pathlib import Path

import torch

from pylitho import Abbe, Hopkins


def two_bars():
    target = torch.zeros(512, 512, dtype=torch.float64)
    target[104:408, 112:208] = 1
    target[104:408, 304:400] = 1
    return target


def simulate():
    target = two_bars()
    mask = target.clone().requires_grad_()
    optics = dict(canvas=512, pixel=1, sigma=.4, NA=1.35, wavelength=193)
    model = Abbe(**optics, source_chunk=2, compact_fft=True)
    full = Abbe(**optics, source_chunk=2)
    hopkins = Hopkins(**optics, circular_source=True, mode_chunk=2, compact_fft=True)

    with torch.no_grad():
        initial = model(mask)
        for other in (full, hopkins):
            torch.testing.assert_close(initial, other(mask), atol=1e-11, rtol=1e-11)

    history = []
    for step in range(20):
        image = model(mask)
        error = (image - target).square()
        history.append(error.detach().mean().item())
        grad, = torch.autograd.grad(error.sum(), mask)
        if step == 0:
            first_grad = grad.detach().clone()
        with torch.no_grad():
            mask.sub_(grad, alpha=.1).clamp_(0, 1)

    with torch.no_grad():
        final = model(mask)
        torch.testing.assert_close(final, full(mask), atol=1e-11, rtol=1e-11)
        history.append((final-target).square().mean().item())
    print("Full Abbe / compact Abbe / compact Hopkins: initial image PASS")
    for step in (0, 1, 5, 10, 20):
        print(f"step={step:2d} MSE={history[step]:.8f}")
    print(f"center intensity: {initial[256,256]:.6f} -> {final[256,256]:.6f}")
    return target, initial, first_grad, mask.detach(), final, history


def plot(path, target, initial, grad, mask, final, history):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    data = [target, initial, grad, mask, final]
    titles = ["1   Target / initial mask", "2   Initial intensity", "3   First gradient",
              "4   Mask after 20 steps", "5   Final intensity"]
    peak = max(initial.max().item(), final.max().item(), 1.)
    bound = grad.abs().max().item()
    for i, (ax, a, title) in enumerate(zip(axes.flat, data, titles)):
        low, high = (-bound, bound) if i == 2 else (0, peak if i in (1,4) else 1.)
        im = ax.imshow(a.numpy(), cmap="RdBu_r" if i == 2 else "gray", vmin=low, vmax=high)
        ax.set_title(title, loc="left")
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=.72)
    ax = axes[1,2]
    ax.set_box_aspect(1)
    ax.set_title("6   Mean squared error", loc="left")
    ax.plot(range(len(history)), history, color="#096d79", marker=".", lw=2)
    ax.set_xlabel("Mask updates")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.grid(alpha=.25)
    fig.savefig(path, dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", type=Path, help="Optional plot output, e.g. demo.png")
    args = parser.parse_args()
    values = simulate()
    if args.plot:
        plot(args.plot, *values)
