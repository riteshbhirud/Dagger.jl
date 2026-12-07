#!/usr/bin/env python3
"""Split one profiled call's wall time by GPU activity, from an nsys trace.

    python3 benchmark/nsys_trace_split.py <label>=<prefix>,<wall seconds> [...]

<prefix> is the --output prefix of
    nsys stats --report cuda_gpu_trace --format csv --output <prefix> <report>.nsys-rep
so the file read is <prefix>_cuda_gpu_trace.csv. The capture covers exactly
the profiled call (cudaProfilerApi range); <wall seconds> is that call's
@elapsed, printed by benchmark/mp_profile.jl.

Buckets, in milliseconds: BLAS kernels (cuBLAS/cuSOLVER and their
cutlass/xmma kernels), conversion kernels (Julia broadcast kernels, which is
how tiles change precision), other kernels, device-to-device copies,
host-to-device and device-to-host copies, memsets, and GPU idle = wall minus
the union of all GPU activity intervals. The buckets are summed durations;
when activities overlap (several streams), their sum exceeds the union, so
"busy (union)" is reported too. Also: kernel launches, and the median gap
between consecutive kernels (start of one minus end of the previous, in start
order; gaps under zero mean overlap and are counted separately).
Prints one markdown table with the labels as columns, and writes the same
numbers to <first prefix>_split.csv.
"""
import csv, os, re, statistics, sys

BLAS = re.compile(r"gemm|syrk|herk|trsm|potrf|getrf|xxtrf|minv|xmma|cutlass|sm\d\d_|ampere_|hopper_|cublas|cusolver|magma|trsv|gemv", re.I)
COPYK = re.compile(r"copy_kernel|span_copy|setindex", re.I)
CONVERT = re.compile(r"broadcast|convert|_cast|demote", re.I)


def rows(path):
    with open(path, newline="") as f:
        lines = [l for l in f if l.strip() and not l.startswith("#")]
    start = next(i for i, l in enumerate(lines) if "," in l)
    return list(csv.DictReader(lines[start:]))


def col(r, *needles):
    for k in r:
        if all(n in (k or "").lower() for n in needles):
            return k
    raise KeyError(needles)


def split(prefix, wall_s):
    tr = rows(prefix + "_cuda_gpu_trace.csv")
    cs, cd, cn = col(tr[0], "start"), col(tr[0], "duration"), col(tr[0], "name")
    acts = []
    for r in tr:
        s, d, name = float(r[cs]), float(r[cd]), r[cn]
        if name.startswith("[CUDA memcpy"):
            k = "DtoD" if "Device-to-Device" in name else ("HtoD/DtoH" if ("Host-to-Device" in name or "Device-to-Host" in name) else "other copy")
        elif name.startswith("[CUDA memset"):
            k = "memset"
        elif BLAS.search(name):
            k = "BLAS"
        elif COPYK.search(name):
            k = "copy kernel"
        elif CONVERT.search(name):
            k = "conversion"
        else:
            k = "other kernel"
        acts.append((s, s + d, d, k, name))
    acts.sort()
    t = {}
    for a in acts:
        t[a[3]] = t.get(a[3], 0.0) + a[2]
    # union of intervals
    busy, cur_s, cur_e = 0.0, None, None
    for s, e, *_ in acts:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    kern = [a for a in acts if a[3] in ("BLAS", "conversion", "copy kernel", "other kernel")]
    gaps = [kern[i][0] - kern[i - 1][1] for i in range(1, len(kern))]
    pos = [g for g in gaps if g >= 0]
    wall_ns = wall_s * 1e9
    span = (acts[-1][1] - acts[0][0]) if acts else 0.0
    return {
        "wall (ms)": wall_ns / 1e6,
        "BLAS kernels (ms)": t.get("BLAS", 0) / 1e6,
        "conversion kernels (ms)": t.get("conversion", 0) / 1e6,
        "copy kernels, Julia (ms)": t.get("copy kernel", 0) / 1e6,
        "other kernels (ms)": t.get("other kernel", 0) / 1e6,
        "device-to-device copies (ms)": t.get("DtoD", 0) / 1e6,
        "host-to-device and device-to-host (ms)": t.get("HtoD/DtoH", 0) / 1e6,
        "memsets (ms)": t.get("memset", 0) / 1e6,
        "GPU busy, union (ms)": busy / 1e6,
        "GPU idle = wall - busy (ms)": (wall_ns - busy) / 1e6,
        "first to last GPU activity (ms)": span / 1e6,
        "kernel launches": len(kern),
        "BLAS / conversion / copy / other launches": f"{sum(a[3]=='BLAS' for a in kern)} / {sum(a[3]=='conversion' for a in kern)} / {sum(a[3]=='copy kernel' for a in kern)} / {sum(a[3]=='other kernel' for a in kern)}",
        "median gap between consecutive kernels (us)": statistics.median(pos) / 1e3 if pos else 0.0,
        "kernels overlapping the previous one": sum(g < 0 for g in gaps),
        "gaps under 10 us: count, total (ms)": f"{sum(g < 1e4 for g in pos)}, {sum(g for g in pos if g < 1e4) / 1e6:.1f}",
        "gaps 10 us to 1 ms: count, total (ms)": f"{sum(1e4 <= g < 1e6 for g in pos)}, {sum(g for g in pos if 1e4 <= g < 1e6) / 1e6:.1f}",
        "gaps over 1 ms: count, total (ms)": f"{sum(g >= 1e6 for g in pos)}, {sum(g for g in pos if g >= 1e6) / 1e6:.1f}",
        "largest gap (ms)": max(pos) / 1e6 if pos else 0.0,
        "unclassified kernel names": sorted({a[4][:60] for a in kern if a[3] == "other kernel"})[:8],
    }


def main(args):
    cols = []
    for a in args:
        label, rest = a.split("=", 1)
        prefix, wall = rest.rsplit(",", 1)
        cols.append((label, split(prefix, float(wall))))
    keys = list(cols[0][1])
    print("| | " + " | ".join(l for l, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k in keys:
        vals = []
        for _, d in cols:
            v = d[k]
            vals.append(f"{v:.1f}" if isinstance(v, float) else (", ".join(v) if isinstance(v, list) else str(v)))
        print(f"| {k} | " + " | ".join(vals) + " |")
    first = args[0].split("=", 1)[1].rsplit(",", 1)[0]
    with open(first + "_split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity"] + [l for l, _ in cols])
        for k in keys:
            w.writerow([k] + [d[k] if not isinstance(d[k], list) else "; ".join(d[k]) for _, d in cols])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
