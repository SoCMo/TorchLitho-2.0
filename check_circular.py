"""GPU cross-check on one ICCAD mask, with a reusable disk cache."""
import argparse
import time
import torch
from pylitho import Abbe, Design, Hopkins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=None)
    p.add_argument("--sigma", type=float, default=.1)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.device < torch.cuda.device_count():
        p.error("Expected a visible CUDA ordinal")
    torch.cuda.set_device(args.device)
    x = torch.as_tensor(Design("benchmark/ICCAD2013/M1_test1.glp").mat(),
                        dtype=torch.float32, device="cuda").reshape(1,1,2048,2048)
    x.requires_grad_()
    torch.manual_seed(7)
    g = torch.randn_like(x)
    abbe = Abbe(2048,1,sigma=args.sigma,source_chunk=args.chunk)
    ref = abbe(x)
    grad, = torch.autograd.grad(ref,x,g)
    start = time.perf_counter()
    hop = Hopkins(2048,1,sigma=args.sigma,circular_source=True,
                  mode_chunk=args.chunk,tcc_dir=args.cache)
    print(f"sigma={args.sigma} modes={len(hop.circular.factors[0][1])} setup={time.perf_counter()-start:.4f}s")
    y = hop(x)
    actual, = torch.autograd.grad(y,x,g)
    for name, a, b in [('image',y,ref),('gradient',actual,grad)]:
        peak = b.abs().max().item()
        if not 0 < peak < float('inf'):
            raise ValueError(name)
        torch.testing.assert_close(a,b,atol=peak*2e-5,rtol=1e-4)
        print(f"{name} relative peak error={(a-b).abs().max().item()/peak:.3g}")
    print("PASS")


if __name__ == "__main__":
    main()
