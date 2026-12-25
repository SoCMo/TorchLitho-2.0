"""One-shot Linux acceptance probe. Does not change login policy or disconnect users."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def logged_in():
    def show(kind, key, prop):
        return subprocess.check_output(
            ["loginctl", "show-"+kind, key, "-p", prop, "--value"],
            text=True, timeout=5).strip()
    sessions = show("user", str(os.getuid()), "Sessions").split()
    return any(show("session", s, "State") != "closing" for s in sessions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("key")
    args = p.parse_args()
    if not re.fullmatch(r"SOC-13-[a-z0-9]{1,32}", args.key):
        p.error("Use a fresh SOC-13 job key")
    os.umask(0o077)
    if subprocess.check_output(["git","branch","--show-current"],text=True).strip() != "task/SOC-13":
        p.error("Use the SOC-13 worktree")
    deadline = time.monotonic()+180
    quiet = None
    while time.monotonic() < deadline:
        if logged_in():
            quiet = None
        elif quiet is None:
            quiet = time.monotonic()
        elif time.monotonic()-quiet >= 20:
            break
        time.sleep(1)
    else:
        raise SystemExit("No verified logout interval, no job submitted")
    start = time.monotonic()
    prompt = ("Read only, do not alter files or contact third parties. Read check_review_job.py. "
              "Reply with SOC13_OFFLINE and the signal used for the interruption test.")
    subprocess.run([sys.executable,"review_job.py","submit",args.key],check=True,
                   input=prompt,text=True,timeout=15)
    folder = Path.home()/".local/state/litho-jobs"/args.key
    observations = 0
    while time.monotonic()-start < 620:
        if logged_in():
            raise SystemExit("Login during test; check job separately")
        observations += 1
        item = json.loads((folder/"state.json").read_text())
        if item["state"] == "done":
            result = (folder/"result-1.txt").read_text()
            if "SOC13_OFFLINE" not in result or "KILL" not in result:
                raise SystemExit("Unexpected review result")
            evidence = dict(quiet_seconds=round(start-quiet,2), samples=observations,
                            elapsed=round(time.monotonic()-start,2), result="verified")
            (folder/"offline.json").write_text(json.dumps(evidence))
            return
        if item["state"] not in ("starting","running"):
            raise SystemExit("Review failed")
        time.sleep(.5)
    raise SystemExit("No completion observed")


if __name__ == "__main__":
    main()
