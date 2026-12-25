"""Linux integration test using disposable fixture jobs only. No model calls."""
import json
import secrets
import subprocess as sp
import sys
import time
from pathlib import Path


def main():
    suffix = secrets.token_hex(5)
    branch = sp.check_output(["git","branch","--show-current"],text=True).strip()
    if branch != "task/SOC-13":
        raise SystemExit("Run in the SOC-13 worktree")
    key = "SOC-13-"+suffix
    def call(action, *args, reject=False):
        r = sp.run([sys.executable,"review_job.py",action,key,*args],
                   text=True, capture_output=True, timeout=15, stdin=sp.DEVNULL)
        if (r.returncode != 0) != reject:
            raise RuntimeError(r.stderr)
        return r.stdout.strip()
    def wait(expected):
        for _ in range(50):
            if call("status") == expected:
                return
            time.sleep(.2)
        raise RuntimeError("Unexpected state: "+call("status"))

    call("submit","--kind","retry-test")
    wait("failed 1 inactive")
    call("submit","--kind","retry-test",reject=True)
    call("retry")
    wait("done 2 inactive")
    call("retry",reject=True)
    key += "c"
    call("submit","--kind","cancel-test")
    wait("running 1 active")
    call("retry",reject=True)
    sp.run(["systemctl","--user","kill","--signal=KILL","litho-job-"+key+".service"],check=True)
    wait("interrupted 1 inactive")
    call("retry")
    wait("running 2 active")
    call("cancel")
    wait("cancelled 2 inactive")
    call("retry",reject=True)
    events = Path.home()/".local/state/litho-jobs"/key/"events.jsonl"
    entries = [json.loads(line) for line in events.read_text().splitlines()]
    if [e["state"] for e in entries] != ["starting","running","interrupted",
                                       "starting","running","cancelled"]:
        raise RuntimeError("Unexpected history")
    if events.stat().st_mode & 0o077 or any(set(e) != {"state","time","attempt"} for e in entries):
        raise RuntimeError("Check private event log")
    print("PASS failure, duplicate, retry, crash, cancellation, log")


if __name__ == "__main__":
    main()
