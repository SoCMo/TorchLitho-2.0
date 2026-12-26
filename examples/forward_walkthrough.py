"""Inspect a single Abbe forward pass for the fixed two-bar tutorial."""
import argparse
from pathlib import Path

import torch

from examples.optics_walkthrough import two_bars
from pylitho import Abbe


def trace():
    mask = two_bars()
    n = mask.shape[0]
    spectrum = torch.fft.fft2(mask)
    # One signed FFT bin is 1/512 cycles per nm for this specific example.
    f = torch.fft.fftfreq(n, d=1/n, dtype=torch.float64)
    ky, kx = torch.meshgrid(f, f, indexing="ij")
    radius = n * 1.35 / 193
    source = ky.square() + kx.square() <= (.4 * radius)**2
    images = []
    fields = {}
    for sy, sx in sorted(zip(ky[source].tolist(), kx[source].tolist())):
        pupil = (ky-sy).square() + (kx-sx).square() < radius**2
        field = torch.fft.ifft2(spectrum * pupil)
        fields[sy, sx] = (pupil, field)
        images.append(field.abs().square())
        print(f"source ({sy:+.0f},{sx:+.0f})   I[256,256]={images[-1][256,256]:.9f}")
    result = torch.stack(images).mean(0)
    assert len(images) == 9 and fields[0,0][0].sum() == 37
    # At (n/2,n/2) each inverse Fourier phase is simply +1 or -1.
    signs = 1 - 2*((ky+kx) % 2)
    center = (spectrum * fields[0,0][0] * signs).sum() / n**2
    torch.testing.assert_close(center, fields[0,0][1][n//2,n//2])
    for compact in (False, True):
        model = Abbe(512, 1, sigma=.4, source_chunk=2, compact_fft=compact)
        torch.testing.assert_close(result, model(mask), atol=1e-11, rtol=1e-11)
    print("DC", spectrum[0,0].item(), "radius", radius)
    for index in [(256,160),(256,208),(256,256)]:
        print(index, "mask", mask[index].item(), "field(0,0)", fields[0,0][1][index].item(),
              "field(0,1)", fields[0,1][1][index].item(), "average I", result[index].item())
    print("Full and compact Abbe: PASS")
    return mask, spectrum, fields, result


def plot(path, mask, spectrum, fields, result):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    a,b,c,d,e,f = axes.flat
    pupil, field = fields[0,0]
    def center(v):
        return torch.fft.fftshift(v)[249:264,249:264].numpy()

    a.imshow(mask, cmap="gray")
    a.axhline(256, color="#2ad2c9", lw=1, ls="--")
    a.set_title("1   Mask  /  row 256", loc="left")
    for ax, data, title in [(b,spectrum,"2   Mask spectrum"),
                            (c,spectrum*pupil,"3   After pupil  (0, 0)")]:
        ax.imshow(center(data.abs().log1p()), cmap="magma", interpolation="nearest",
                  vmin=0, vmax=spectrum.abs().max().log1p().item())
        ax.set_xticks([1,4,7,10,13],[-6,-3,0,3,6])
        ax.set_yticks([1,4,7,10,13],[-6,-3,0,3,6])
        ax.set_title(title, loc="left")
    c.add_patch(plt.Circle((7,7),512*1.35/193,fill=False,color="#2ad2c9",lw=1.5))
    d.imshow(field.real,cmap="RdBu_r",vmin=-1.1,vmax=1.1)
    d.set_title("4   Real field  (0, 0)",loc="left")
    e.imshow(result,cmap="gray",vmin=0,vmax=1.1)
    e.set_title("5   Intensity  /  9 sources",loc="left")
    for ax in (a,d,e):
        ax.set_axis_off()
    f.set_box_aspect(1)
    f.plot(mask[256],ls="--",lw=1.4,label="Mask",color="#606970")
    f.plot(field[256].abs().square(),label="Center source",color="#db6b21")
    f.plot(result[256],label="9-source mean",color="#007e82",lw=2)
    f.set_title("6   Cross section  /  row 256",loc="left")
    f.set_xlabel("Column (1 nm per pixel)")
    f.set_xlim(0,511)
    f.set_ylim(-.04,1.85)
    f.grid(alpha=.2)
    f.legend(loc="upper center",frameon=False)
    fig.savefig(path,dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot",type=Path)
    args = parser.parse_args()
    values = trace()
    if args.plot:
        plot(args.plot,*values)
