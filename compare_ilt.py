"""Short projected mask optimization on ICCAD, without a resist model."""
import torch
from pylitho import Abbe, Design
from pylitho.sim.abbe.gradient import AbbeGradient


def compare(case):
    target = torch.as_tensor(Design(f"benchmark/ICCAD2013/M1_test{case}.glp").mat(),
                             device="cuda", dtype=torch.float32).reshape(2048,2048)
    model = Abbe(canvas=2048, pixel=1)
    old = AbbeGradient(pixel=1, defocus=None)
    for legacy in (True, False):
        mask = target.clone().requires_grad_()
        for i in range(21):
            residual = model(mask)-target
            if i in (0, 5, 20):
                print(f"case={case} legacy={legacy} step={i} MSE={residual.detach().square().mean().item():.8f}")
            if i == 20:
                break
            with torch.no_grad():
                if legacy:
                    update = old(mask)*(2*residual)
                else:
                    update, = torch.autograd.grad(residual, mask, 2*residual)
                mask.sub_(0.1*update).clamp_(0,1)


if __name__ == "__main__":
    for case in (1, 2):
        compare(case)
