"""Compare periodic Abbe tiles against a full-grid reference on four ICCAD cases."""
import torch
from pylitho import Design
from pylitho.tiling import tiled_abbe
from pylitho.sim.abbe.simulate import AbbeSim


def main():
    def case(i):
        return torch.as_tensor(Design(f"benchmark/ICCAD2013/M1_test{i}.glp").mat(),
                               dtype=torch.float32)
    x = torch.cat([torch.cat([case(i),case(i+1)],1) for i in (1,3)]).cuda()
    x = x.roll((379,713),(0,1)).requires_grad_()
    g = x.detach() - .25
    core = 1024
    pos = torch.arange(4096, device=x.device)
    band = ((pos+32)%core < 64) & (pos>=32) & (pos<4064)
    seam = band[:,None] | band

    def evaluate(fn):
        torch.cuda.reset_peak_memory_stats()
        y = fn(x)
        grad, = torch.autograd.grad(y,x,g)
        print("peakMiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        return y.detach().cpu(), grad.cpu()

    ref = evaluate(AbbeSim(pixel=1,defocus=None,source_chunk=1,recompute=True))
    seam = seam.cpu()
    for halo in (0,128,256,512):
        print("halo",halo,flush=True)
        actual = evaluate(lambda mask: tiled_abbe(mask,core,halo))
        for key,a,b in zip(("image","gradient"),actual,ref):
            delta = (a-b).abs()
            if not torch.isfinite(delta).all():
                raise ValueError("nonfinite")
            print(key, "relL2 %.5f seamMAE %.5f interiorMAE %.5f max %.5f" %
                  (delta.norm()/b.norm(), delta[seam].mean(),delta[~seam].mean(),delta.max()),
                  flush=True)


if __name__ == "__main__":
    main()
