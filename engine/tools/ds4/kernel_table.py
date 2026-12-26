#!/usr/bin/env python3
"""Registers, stack (spills), shared memory and code size of every CUDA kernel in a binary, from its cubins.

  kernel_table.py build/maya-ds4 > kernels.tsv         (needs cuobjdump)
  kernel_table.py --diff before.tsv after.tsv          kernels that are new, gone or changed
"""
import collections
import os
import struct
import subprocess
import sys
import tempfile

FRAME, STACK, REGS = 0x11, 0x12, 0x2F   # .nv.info attributes: the frame, the least stack, the registers


def cubin(path, rows):
    d = open(path, "rb").read()
    if d[:4] != b"\x7fELF" or d[4] != 2:
        return
    shoff, = struct.unpack_from("<Q", d, 0x28)
    size, n, names = struct.unpack_from("<HHH", d, 0x3A)
    sec = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * size) for i in range(n)]
    text = lambda off: d[off:d.index(b"\0", off)].decode()
    name = [text(sec[names][4] + s[0]) for s in sec]
    if ".nv.info" not in name:   # (a file without a kernel)
        return
    code = {nm[6:]: s[5] for nm, s in zip(name, sec) if nm.startswith(".text.")}
    shared = {nm[11:]: s[5] for nm, s in zip(name, sec) if nm.startswith(".nv.shared.")}
    symtab = name.index(".symtab")
    strings = sec[sec[symtab][6]][4]
    symbol = lambda i: text(strings + struct.unpack_from("<I", d, sec[symtab][4] + 24 * i)[0])
    value = collections.defaultdict(dict)
    info = sec[name.index(".nv.info")]
    at, end = info[4], info[4] + info[5]
    while at + 4 <= end:
        fmt, attr, arg = struct.unpack_from("<BBH", d, at)
        at += 4
        if fmt != 4:   # (4: a sized value follows, else the value is in the header)
            continue
        if attr in (FRAME, STACK, REGS) and arg == 8:
            i, v = struct.unpack_from("<II", d, at)
            value[symbol(i)][attr] = v
        at += arg
    for k, bytes_ in code.items():
        v = value.get(k, {})
        rows.append((k, v.get(REGS, 0), max(v.get(FRAME, 0), v.get(STACK, 0)), shared.get(k, 0), bytes_ // 16))


def table(binary):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump", "-xelf", "all", os.path.abspath(binary)], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL)
        for f in sorted(os.listdir(tmp)):
            cubin(os.path.join(tmp, f), rows)
    names = subprocess.run(["c++filt"], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout
    names = names.split("\n") if names else [r[0] for r in rows]
    print("kernel\tregisters\tstack_bytes\tshared_bytes\tinstructions")
    for nm, r in sorted(zip(names, rows)):
        print(nm.split("(")[0] if nm.count("(") == 1 else nm, *r[1:], sep="\t")
    spill = [nm for nm, r in zip(names, rows) if r[2]]
    print(f"{len(rows)} kernels, {len(spill)} with stack bytes", file=sys.stderr)
    for nm in spill:
        print("  stack:", nm[:200], file=sys.stderr)


def diff(before, after):
    def load(p):
        out = collections.defaultdict(list)
        for line in open(p).read().splitlines()[1:]:
            k, *v = line.split("\t")
            out[k].append(tuple(map(int, v)))
        return {k: sorted(v) for k, v in out.items()}
    a, b = load(before), load(after)
    show = lambda v: ", ".join(f"{r} regs {s} B stack {m} B shared {i} instr" for r, s, m, i in v)
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print(k[:240])
            print("   before:", show(a[k]) if k in a else "-")
            print("   after: ", show(b[k]) if k in b else "-")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--diff":
        diff(*sys.argv[2:])
    elif len(sys.argv) == 2:
        table(sys.argv[1])
    else:
        sys.exit(__doc__)
