"""SOC-7 fixed-grid Abbe microbenchmark. No production defaults changed."""
import statistics
import time

import torch
from pylitho import Abbe, Design


def main():
    x = torch.as_tensor(Design("benchmark/ICCAD2013/M1_test1.glp").mat(),
                        device="cuda", dtype=torch.float32).reshape(1,1,2048,2048)
    x.requires_grad_()
    torch.manual_seed(7)
    g = torch.randn_like(x)
    f = torch.fft.fftfreq(2048, device=x.device)
    cut = 1.35/193
    i,j = torch.where(f[:,None].square()+f.square() <= (.1*cut)**2)
    pupils = []
    for r,c in zip(i.split(2),j.split(2)):
        radius = torch.sqrt((f[:,None]-f[r,None,None]).square()+
                            (f-f[c,None,None]).square())
        pupils.append((radius < cut).float())

    def evaluate(mode):
        if mode == "public":
            y = Abbe(2048,1,sigma=.1,source_chunk=2)(x)
        else:
            with torch.autocast("cuda", enabled=mode=="amp"):
                spec = torch.fft.fft2(x).unsqueeze(-3)
                y = 0
                for p in pupils:
                    field = torch.fft.ifft2(spec*p)
                    if mode == "addcmul":
                        power = torch.addcmul(field.real.square(),field.imag,field.imag)
                    else:
                        power = field.abs().square()
                    y = y + power.sum(-3)
                y = y/i.numel()
        return y.detach(), torch.autograd.grad(y,x,g)[0]

    def bench(name, run, ref):
        for _ in range(4):
            actual = run()
        for a,b in zip(actual,ref):
            torch.testing.assert_close(a,b,atol=b.abs().max().item()*2e-5,rtol=1e-4)
        torch.cuda.synchronize()
        samples = []
        for _ in range(15):
            start = time.perf_counter()
            run()
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-start)*1000)
        print(name, "checked median ms", round(statistics.median(samples),3),flush=True)

    ref = evaluate("public")
    for mode in ("public","cached","amp","addcmul"):
        bench(mode,lambda: evaluate(mode),ref)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            evaluate("cached")
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        result = evaluate("cached")

    def replay():
        graph.replay()
        return result
    bench("graph",replay,ref)
    with torch.no_grad():
        x.mul_(.75)
        g.neg_()
    for a,b in zip(replay(),evaluate("public")):
        torch.testing.assert_close(a,b,atol=b.abs().max().item()*2e-5,rtol=1e-4)
    print("Changed input and gradient replay PASS")


if __name__ == "__main__":
    main()
