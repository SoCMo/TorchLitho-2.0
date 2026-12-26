"""Offline, fixed-workload acceptance run. No network or machine identifiers."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys


def card_counts(visible):
    if type(visible) is not int or visible < 1:
        raise ValueError("Expected at least one visible CUDA device")
    return [n for n in (1, 2, 4, 8) if n <= visible]


def validate(row, model, policy, n, rounds):
    if (row["model"],row["schedule"],row["gpus"],row["rounds"]) != (model,policy,n,rounds):
        raise ValueError("Unexpected configuration")
    for key in ("completed","seconds","peak_mib","resident"):
        if len(row[key]) != n:
            raise ValueError("Missing device data")
    counts = row["completed"]
    if sum(counts) != rounds*8 or any(type(v) is not int or v < 0 for v in counts):
        raise ValueError("Invalid task total")
    if policy == "static" and len(set(counts)) != 1:
        raise ValueError("Uneven static work")
    if any(not math.isfinite(v) or v <= 0 for v in row["seconds"]+row["peak_mib"]):
        raise ValueError("Invalid timing or memory")
    if row["resident"] != [1]*n:
        raise ValueError("Inputs not resident on all cards")
    wall = row["wall_seconds"]
    if not math.isfinite(wall) or wall < max(row["seconds"]):
        raise ValueError("Invalid global time span")
    return sum(counts)/wall


def run(*args):
    proc = subprocess.run([sys.executable,*args],text=True,stdout=subprocess.PIPE)
    if proc.returncode:
        print(proc.stdout[-1200:], file=sys.stderr)
        proc.check_returncode()
    return proc.stdout.splitlines()


def verify_devices(order):
    for device in order:
        print(f"Checking optics cuda:{device}", flush=True)
        if "PASS" not in run("check_circular.py","--sigma","0.1","--device",str(device)):
            raise RuntimeError(f"Missing optical verification for cuda:{device}")


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--output",type=Path,required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--topology", action="store_true", help="Require verified 4+4 SYS groups")
    mode.add_argument("--devices", help="Explicit visible CUDA order, comma-separated")
    args = p.parse_args()
    if args.rounds < 1 or args.output.exists():
        p.error("Use positive rounds and a new output path")
    from gpu_topology import topology, device_order
    visible = torch.cuda.device_count()
    cards = card_counts(visible)
    rows = None
    if args.topology:
        if visible != 8:
            p.error("--topology requires exactly eight visible GPUs")
        order, rows = topology(visible)
    else:
        order = device_order(args.devices, cards[-1], visible)
    print("CUDA order",order,"smi order", [rows[i] for i in order] if rows else "unverified",
          flush=True)
    rev = subprocess.check_output(["git","rev-parse","--short","HEAD"],text=True).strip()
    names = [torch.cuda.get_device_name(i) for i in order]
    if len(set(names)) != 1:
        p.error("Select a homogeneous GPU set")
    verify_devices(order)
    header = dict(optics_verified=order,cuda_order=order,smi_by_cuda=rows,commit=rev,gpu=names[0],torch=torch.__version__,cuda=torch.version.cuda,
                  cards=cards,rounds=args.rounds,backward=True,chunk=2,batch=1,sigma=.1)
    print(rev,names[0],"torch",header["torch"],"CUDA",header["cuda"],
          "cards",cards,"tasks",8*args.rounds,"optics PASS",flush=True)
    with args.output.open("x",encoding="utf8") as out:
        print(json.dumps(header),file=out,flush=True)
        for model in ("Abbe","Hopkins"):
            for policy in ("static","dynamic"):
                fields = []
                for n in cards:
                    devices = ",".join(map(str,order[:n]))
                    print(f"Running {model} {policy} N={n} cuda={devices} rounds={args.rounds}",
                          file=sys.stderr, flush=True)
                    lines = run("bench_scale.py","--json-line","--devices",devices,"--model",model,
                                "--schedule",policy,"--gpus",str(n),"--rounds",str(args.rounds),
                                "--batch","1","--chunk","2","--sigma","0.1","--backward")
                    result, = [line[7:] for line in lines if line.startswith("RESULT ")]
                    row = json.loads(result)
                    if row["devices"] != order[:n]:
                        raise ValueError("Unexpected GPU order")
                    rate = validate(row,model,policy,n,args.rounds)
                    print(result,file=out,flush=True)
                    fields.append(f"{rate:.1f}/{max(row['peak_mib']):.0f}")
                    if n == cards[-1]:
                        detail = " ".join(f"{c}/{s:.3f}/{m:.0f}" for c,s,m in
                                          zip(row["completed"],row["seconds"],row["peak_mib"]))
                print(model,policy,*fields,flush=True)
                print(f"N={n} jobs/sec/MiB",detail,flush=True)
    print("Matrix complete",flush=True)


if __name__ == "__main__":
    main()
