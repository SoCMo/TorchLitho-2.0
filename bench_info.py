#!/usr/bin/env python3
"""Print NVIDIA GPU index, name, driver, and total/free memory (MiB)."""

import csv
import shutil
import subprocess
import sys

FIELDS = ("index", "name", "driver_version", "memory.total", "memory.free")


def query():
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise RuntimeError(
            "nvidia-smi not found; install the NVIDIA driver or add nvidia-smi to PATH"
        )
    cmd = [
        exe,
        "--query-gpu=" + ",".join(FIELDS),
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("nvidia-smi timed out") from exc
    except OSError as exc:
        raise RuntimeError(f"failed to run nvidia-smi: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit status {proc.returncode}"
        raise RuntimeError(f"nvidia-smi failed: {detail}")

    rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        row = [cell.strip() for cell in next(csv.reader([line]))]
        if len(row) != len(FIELDS):
            raise RuntimeError(f"unexpected nvidia-smi output: {line!r}")
        rows.append(row)
    if not rows:
        raise RuntimeError("nvidia-smi reported no GPUs")
    return rows


def main():
    try:
        rows = query()
    except RuntimeError as exc:
        print(f"bench_info: {exc}", file=sys.stderr)
        return 1
    for index, name, driver, total, free in rows:
        print(
            f"GPU {index}: {name} | driver {driver} | "
            f"memory {total} MiB total, {free} MiB free"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
