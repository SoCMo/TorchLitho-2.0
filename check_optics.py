"""Offline checks of the optional vector source and in-process TCC cache."""
import time

import torch
from pylitho import Abbe, Design, Hopkins


def main():
    x = torch.as_tensor(Design("benchmark/ICCAD2013/M1_test1.glp").mat(),
                        device="cuda", dtype=torch.float32).reshape(1,1,2048,2048)
    x.requires_grad_()
    torch.testing.assert_close(Abbe(2048,1)(x), Abbe(2048,1,source_chunk=1)(x))
    for chunk in (1, 3, 8):
        sim = Abbe(2048,1,sigma=.1,source_chunk=chunk)
        y = sim(x)
        grad, = torch.autograd.grad(y.square().mean(), x)
        if chunk == 1:
            ref, ref_grad = y.detach(), grad
        else:
            torch.testing.assert_close(y,ref,atol=2e-5,rtol=1e-4)
            torch.testing.assert_close(grad,ref_grad,atol=ref_grad.abs().max().item()*2e-5,rtol=1e-4)
        print(f"Abbe chunk={chunk} checked")
    Hopkins.clear_tcc_cache()
    for mode in ("cold","warm"):
        start = time.perf_counter()
        sim = Hopkins(2048,1,cache_tcc=True)
        print(f"Hopkins {mode} constructor={time.perf_counter()-start:.4f}s")
        y = sim(x)
        grad, = torch.autograd.grad(y.square().mean(),x)
        if mode == "cold":
            ref, ref_grad = y.detach(), grad
        else:
            torch.testing.assert_close(y,ref,atol=0,rtol=0)
            torch.testing.assert_close(grad,ref_grad,atol=0,rtol=0)
    print("PASS")


if __name__ == "__main__":
    main()
