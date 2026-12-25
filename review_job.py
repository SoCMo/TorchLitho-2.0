"""One-shot, read-only DeepSeek reviews on a Linux systemd user host."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from tempfile import TemporaryDirectory


def publish(folder, request):
    # The submit lock serializes publishers. Rename on the same filesystem.
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)
        (stage/"request.json").write_text(json.dumps(request))
        record(stage, "starting", 1)
        stage.rename(folder)


HOME = Path.home()
BASE = HOME / ".local/state/litho-jobs"


def record(folder, state, attempt):
    item = dict(state=state, attempt=attempt, time=time.time())
    with (folder/"events.jsonl").open("a") as out:
        print(json.dumps(item), file=out, flush=True)
    tmp = folder/"state.tmp"
    tmp.write_text(json.dumps(item))
    tmp.replace(folder/"state.json")


def worker(folder, attempt):
    request = json.loads((folder/"request.json").read_text())
    record(folder, "running", attempt)
    try:
        for args, expected in [(["rev-parse","HEAD"], request["head"]),
                               (["branch","--show-current"], "task/"+folder.name.rsplit("-",1)[0])]:
            if sp.check_output(["git",*args], cwd=request["checkout"], text=True).strip() != expected:
                raise RuntimeError("Checkout changed")
        if request["kind"] == "retry-test":
            if attempt == 1:
                raise RuntimeError("deliberate failure")
        elif request["kind"] == "cancel-test":
            time.sleep(120)
        else:
            cmd = [str(HOME/".local/bin/dsh"), "headless", "--patch",
                   str(HOME/".dsh/litho-account.yml"), "--permission-mode",
                   "read-only", "--approval-policy", "never", "-"]
            with (folder/f"result-{attempt}.txt").open("x") as output:
                sp.run(cmd, cwd=request["checkout"], input=request["prompt"],
                       text=True, stdout=output, stderr=sp.DEVNULL, check=True)
    except Exception:
        record(folder, "failed", attempt)
        raise
    record(folder, "done", attempt)


def control(*args):
    return sp.run(["systemctl","--user",*args],capture_output=True,text=True,check=True).stdout.strip()


def main():
    import fcntl
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["submit","retry","cancel","status","_worker"])
    p.add_argument("key")
    p.add_argument("--kind", choices=["review","retry-test","cancel-test"], default="review")
    p.add_argument("--attempt", type=int)
    a = p.parse_args()
    if not re.fullmatch(r"SOC-[1-9][0-9]*-[a-z0-9]{1,32}", a.key):
        p.error("Expected SOC-N-jobid")
    folder = BASE/a.key
    unit = "litho-job-"+a.key+".service"
    if a.action == "_worker":
        if not os.environ.get("INVOCATION_ID") or os.getenv("LITHO_JOB") != a.key:
            p.error("Internal entry point")
        item = json.loads((folder/"state.json").read_text())
        if item["state"] != "starting" or item["attempt"] != a.attempt:
            p.error("Stale attempt")
        worker(folder, a.attempt)
        return
    if a.action == "submit":
        if folder.exists():
            raise SystemExit("duplicate key; inspect status")
        prompt = sys.stdin.read(4097) if a.kind == "review" else ""
        if a.kind == "review" and (not prompt.strip() or len(prompt) > 4096):
            p.error("Supply a reviewed prompt on stdin (1..4096 characters)")
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.action == "submit":
            if folder.exists():
                raise SystemExit("duplicate key; inspect status")
            root = sp.check_output(["git","rev-parse","--show-toplevel"],text=True).strip()
            branch = sp.check_output(["git","branch","--show-current"],text=True).strip()
            if branch != "task/"+a.key.rsplit("-",1)[0]:
                p.error("Use the matching isolated task branch")
            publish(folder, dict(
                prompt=prompt, kind=a.kind, checkout=root,
                head=sp.check_output(["git","rev-parse","HEAD"],text=True).strip()))
            attempt = 1
        else:
            state = json.loads((folder/"state.json").read_text())
            attempt = state["attempt"]
            active = control("show",unit,"--property=ActiveState","--value")
            if state["state"] in ("starting","running") and active in ("inactive","failed"):
                state = json.loads((folder/"state.json").read_text())
                if state["state"] in ("starting","running"):
                    record(folder,"interrupted",attempt)
                    state["state"] = "interrupted"
            if a.action == "status":
                print(state["state"],attempt,active)
                return
            if a.action == "cancel":
                if state["state"] not in ("starting","running"):
                    raise SystemExit("not running")
                control("stop",unit)
                if json.loads((folder/"state.json").read_text())["state"] in ("starting","running"):
                    record(folder,"cancelled",attempt)
                return
            if state["state"] not in ("failed","interrupted") or active not in ("inactive","failed"):
                raise SystemExit("retry denied")
            if attempt >= 3:
                raise SystemExit("retry limit")
            attempt += 1
            record(folder,"starting",attempt)
        sp.run(["systemd-run","--user","--collect","--unit="+unit,
                "--setenv=LITHO_JOB="+a.key,"--property=UMask=0077","--property=RuntimeMaxSec=600",
                "--property=KillMode=control-group","--property=TimeoutStopSec=10",
                "--setenv=PATH="+str(HOME/".local/bin")+":/usr/local/bin:/usr/bin:/bin",
                sys.executable,str(Path(__file__).resolve()),"_worker",a.key,
                "--attempt",str(attempt)],check=True)


if __name__ == "__main__":
    main()
