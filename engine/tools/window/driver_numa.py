"""On which NUMA node does the NVIDIA driver's host memory of a process lie? Reads /proc only; needs root for the page map.

usage: driver_numa.py PID

The two large mappings are the GPUs' command buffers, in the order the contexts were made. MAYA_DS4_GPU_NEAR=1 puts each
on its GPU's node; without it both follow the thread that opened the GPUs.
"""
import collections
import re
import struct
import sys

PAGE = 4096
BIG = 64 << 20


def zones():
    out, node, span = [], None, 0
    for line in open("/proc/zoneinfo"):
        if m := re.match(r"Node (\d+), zone", line):
            node = int(m[1])
        elif m := re.match(r"\s+spanned\s+(\d+)", line):
            span = int(m[1])
        elif (m := re.match(r"\s+start_pfn:\s+(\d+)", line)) and span:
            out.append((int(m[1]), int(m[1]) + span, node))
    return out


def mappings(pid):
    for line in open(f"/proc/{pid}/maps"):
        p = line.split()
        if len(p) >= 6 and re.fullmatch(r"/dev/nvidia(ctl|-uvm|\d+)", p[5]):
            a, b = (int(x, 16) for x in p[0].split("-"))
            yield a, b, p[5]


def main():
    pid, where = sys.argv[1], zones()
    big, small = [], collections.Counter()
    with open(f"/proc/{pid}/pagemap", "rb", buffering=0) as pm:
        for a, b, name in mappings(pid):
            pm.seek(a // PAGE * 8)
            nodes = collections.Counter()
            for (v,) in struct.iter_unpack("<Q", pm.read(min((b - a) // PAGE, 4096) * 8)):
                if v >> 63 & 1:   # present; device memory lies in no zone
                    pfn = v & ((1 << 55) - 1)
                    nodes.update(n for lo, hi, n in where if lo <= pfn < hi)
            if name == "/dev/nvidiactl" and b - a >= BIG:
                big.append(f"{(b - a) >> 20} MB on node {'/'.join(map(str, nodes)) or '?'}")
            else:
                for n, k in nodes.items():
                    small[name, n] += k * PAGE >> 10
    print("command buffers:", ", ".join(big) or "none found")
    print("other mappings:", ", ".join(f"{k} KB of {n} on node {i}" for (n, i), k in sorted(small.items())) or "none")


if __name__ == "__main__":
    main()
