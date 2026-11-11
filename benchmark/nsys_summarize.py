#!/usr/bin/env python3
"""Summarize `nsys stats` CSV reports for the bandwidth study (Step 4).

    python3 benchmark/nsys_summarize.py <prefix> [<prefix> ...]

Each <prefix> is the --output prefix given to
    nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
               --format csv --output <prefix> <report>.nsys-rep
so the files read are <prefix>_cuda_gpu_kern_sum.csv, ..._mem_time_sum.csv and
..._mem_size_sum.csv. Columns are found by header name, since they differ
between nsys versions. Prints one markdown row per prefix:
kernel time by class (GEMM family, conversion, other), copy bytes and time
by direction, and the achieved copy bandwidth (bytes / copy time).
"""
import csv
import os
import re
import sys

GEMM = re.compile(r"gemm|syrk|herk|trsm|potrf|getrf|xmma|cutlass|sm\d\d_|ampere_|hopper_|cublas|magma", re.I)
CONVERT = re.compile(r"broadcast|convert|copy_kernel|_cast|demote", re.I)


def read_rows(path):
    if not os.path.isfile(path):
        return None
    with open(path, newline="") as f:
        lines = [l for l in f if l.strip() and not l.startswith("#")]
    # nsys may print a banner line before the header: start at the first line with a comma
    start = next((i for i, l in enumerate(lines) if "," in l), None)
    if start is None:
        return []
    return list(csv.DictReader(lines[start:]))


def col(row, *needles):
    for k in row:
        kl = (k or "").lower()
        if all(n in kl for n in needles):
            return k
    raise KeyError(f"no column with {needles} in {list(row)}")


def num(x):
    return float(str(x).replace(",", "")) if x not in (None, "") else 0.0


def direction(op):
    o = op.lower()
    for key, name in (("host-to-device", "HtoD"), ("device-to-host", "DtoH"),
                      ("device-to-device", "DtoD"), ("peer-to-peer", "PtoP"), ("memset", "memset")):
        if key in o:
            return name
    return op.strip("[] ")


def summarize(prefix):
    out = {"prefix": os.path.basename(prefix)}
    kern = read_rows(prefix + "_cuda_gpu_kern_sum.csv")
    t = {"gemm": 0.0, "convert": 0.0, "other": 0.0}
    if kern:
        tc, nc = col(kern[0], "total time"), col(kern[0], "name")
        for r in kern:
            name, ns = r[nc], num(r[tc])
            cls = "gemm" if GEMM.search(name) else "convert" if CONVERT.search(name) else "other"
            t[cls] += ns
    out.update({f"kern_{k}_ms": v / 1e6 for k, v in t.items()})
    mtime = read_rows(prefix + "_cuda_gpu_mem_time_sum.csv") or []
    msize = read_rows(prefix + "_cuda_gpu_mem_size_sum.csv") or []
    times, sizes = {}, {}
    if mtime:
        tc, oc = col(mtime[0], "total time"), col(mtime[0], "operation")
        for r in mtime:
            times[direction(r[oc])] = times.get(direction(r[oc]), 0.0) + num(r[tc])
    if msize:
        sc, oc = col(msize[0], "total", "mb"), col(msize[0], "operation")
        for r in msize:
            sizes[direction(r[oc])] = sizes.get(direction(r[oc]), 0.0) + num(r[sc])
    out["copies"] = {d: (sizes.get(d, 0.0), times.get(d, 0.0) / 1e6) for d in sorted(set(times) | set(sizes))}
    return out


def main(prefixes):
    print("| run | GEMM-family kernels (ms) | conversion kernels (ms) | other kernels (ms) | copies: MB, ms, GB/s by direction |")
    print("|---|---|---|---|---|")
    for p in prefixes:
        s = summarize(p)
        cp = "; ".join(f"{d} {mb:.0f} MB {ms:.1f} ms {(mb / 1e3) / (ms / 1e3) if ms > 0 else 0:.1f} GB/s"
                       for d, (mb, ms) in s["copies"].items() if d != "memset") or "none"
        print(f"| {s['prefix']} | {s['kern_gemm_ms']:.1f} | {s['kern_convert_ms']:.1f} | {s['kern_other_ms']:.1f} | {cp} |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
