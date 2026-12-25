"""Compare two SOC-10 results on the same hardware and software stack."""
import argparse
import json
import math
import statistics
from pathlib import Path
from check_ilt import validate_curve


def compare(base, trial, time_limit=.2, memory_limit=.1):
    for key in ("gpu","torch","cuda","focus_nm","dose","sigma","steps","seed","learning_rate"):
        if base[key] != trial[key]:
            raise ValueError(f"Incompatible {key}")
    expected = {f"{i}-{name}" for i in (1,2) for name in ("Abbe","Hopkins")}
    failures = []
    for report in (base, trial):
        if set(report["runs"]) != expected:
            raise ValueError("Missing or unexpected case")
        for run in report["runs"].values():
            validate_curve(run["curve"],report["steps"])
            times = run["step_ms"]
            if len(times) != report["steps"] or not all(
                    math.isfinite(x) and x > 0 for x in times+[run["peak_mib"]]):
                raise ValueError("Invalid performance samples")
    for case in sorted(expected):
        a,b = base["runs"][case],trial["runs"][case]
        if any(not math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-4)
               for ar,br in zip(a["curve"],b["curve"]) for x,y in zip(ar,br)):
            failures.append(case+" curve")
        if statistics.median(b["step_ms"]) > statistics.median(a["step_ms"])*(1+time_limit):
            failures.append(case+" time")
        if b["peak_mib"] > a["peak_mib"]*(1+memory_limit):
            failures.append(case+" memory")
    return failures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline",type=Path)
    p.add_argument("trial",type=Path)
    args = p.parse_args()
    issues = compare(json.loads(args.baseline.read_text()),json.loads(args.trial.read_text()))
    if issues:
        raise SystemExit("Review: "+", ".join(issues))
    print("PASS")
