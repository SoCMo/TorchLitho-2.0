"""Match visible CUDA ordinals to nvidia-smi rows without changing visibility."""
import ctypes
import re
import subprocess
import sys


def pci_key(address):
    fields = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])",
                          address.strip())
    if not fields:
        raise ValueError("Unrecognized PCI address")
    return tuple(int(x, 16) for x in fields.groups())


def cuda_bus_ids(count):
    driver = (ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32"
              else ctypes.CDLL("libcuda.so.1"))
    if driver.cuInit(0):
        raise RuntimeError("Cannot initialize CUDA driver")
    result = []
    for ordinal in range(count):
        device = ctypes.c_int()
        buf = ctypes.create_string_buffer(32)
        if (driver.cuDeviceGet(ctypes.byref(device), ordinal) or
                driver.cuDeviceGetPCIBusId(buf, len(buf), device)):
            raise RuntimeError(f"Cannot read PCI address for cuda:{ordinal}")
        result.append(buf.value.decode("ascii"))
    return result


def match_rows(buses, listing):
    lookup = {}
    for line in listing.strip().splitlines():
        index, bus = line.split(",")
        key = pci_key(bus)
        if key in lookup:
            raise ValueError("Ambiguous nvidia-smi PCI addresses")
        lookup[key] = int(index)
    rows = [lookup.get(pci_key(bus)) for bus in buses]
    if None in rows or len(set(rows)) != len(rows):
        raise ValueError("Cannot uniquely match CUDA devices to nvidia-smi (check MIG/visibility)")
    return rows


def group_order(rows, matrix):
    """Require two complete 4-card groups, with SYS on every cross-group pair."""
    lines = [line.split() for line in re.sub(r"\x1b\[[0-9;]*m", "", matrix).splitlines()
             if line.strip()]
    names = [f"GPU{i}" for i in rows]
    if len(set(names)) != 8 or len(names) != 8 or not lines:
        raise ValueError("Expected eight distinct GPU rows")
    header = lines[0]
    table = {line[0]: line[1:] for line in lines[1:] if line[0] in names}
    if any(header.count(name) != 1 or name not in table for name in names):
        raise ValueError("Incomplete GPU topology")
    def link(i, j):
        row = table[names[i]]
        k = header.index(names[j])
        return row[k] if k < len(row) else ""
    local = {"PIX", "PXB", "PHB", "NODE"}
    first = [0] + [j for j in range(1,8) if link(0,j) in local]
    if len(first) != 4:
        raise ValueError("Expected four local GPUs and four SYS peers")
    for i in range(8):
        for j in range(8):
            allowed = {"X"} if i == j else local if (i in first) == (j in first) else {"SYS"}
            if link(i,j) not in allowed or link(i,j) != link(j,i):
                raise ValueError(f"Unexpected link {names[i]} to {names[j]}")
    return first + [j for j in range(8) if j not in first]


def topology(count):
    buses = cuda_bus_ids(count)
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id",
                                       "--format=csv,noheader"], text=True)
    rows = match_rows(buses, listing)
    for i, row in enumerate(rows):
        print(f"cuda:{i} -> GPU{row} PCI {buses[i]}", flush=True)
    matrix = subprocess.check_output(["nvidia-smi","topo","-m"],text=True)
    return group_order(rows, matrix), rows


def device_order(value, count, visible):
    ids = list(range(count)) if value is None else [int(v) for v in value.split(",")]
    if len(ids) != count or len(set(ids)) != count or any(i < 0 or i >= visible for i in ids):
        raise ValueError("Expected one distinct visible CUDA ordinal per worker")
    return ids
