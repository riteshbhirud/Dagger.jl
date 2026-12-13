"""Build index.html and figures/*.svg from data/ (run from this directory).

    python3 build.py

Needs Python 3 with matplotlib. Every number on the page comes from the files
in data/, which are copies of the job outputs listed in the page footer.
"""
import csv, json, os, re
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})

ACCS = ["0.0001", "1.0e-6", "1.0e-8"]
ACC = {"0.001": "1e-3", "0.0001": "1e-4", "1.0e-6": "1e-6", "1.0e-8": "1e-8"}


def load(name):
    """Rows of a benchmark CSV, keyed by (n, tile, accuracy, variant)."""
    with open(os.path.join(DATA, name)) as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    return {(r["n"], r["tile"], r["accuracy"], r["variant"]): r for r in csv.DictReader(lines)}


def num(x):
    return float(x) if x not in ("", None) else None


def esc0(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def commit(name):
    """The dagger_commit recorded in a CSV's header. The Dec 2 jobs ran a worktree of
    b6342cd5 plus the Step 5 patch, identical in src/ and ext/ to 2e98b199, and
    their headers say b6342cd5; they are tagged 2e98b199."""
    with open(os.path.join(DATA, name)) as f:
        m = re.search(r"dagger_commit=(\w+)", f.read())
    c = m.group(1) if m else "?"
    return "2e98b199" if c == "b6342cd5" else c


# (op, GPU, number of GPUs, files of the two processes, mixed variant, same-driver variant[, targets])
GROUPS = [
    ("Cholesky", "A100", 1, ["cholesky_a100_job2415819.csv", "cholesky_a100_job2447351.csv"], "mp", "mp_f64"),
    ("Cholesky", "H100", 1, ["cholesky_h100_job2415820.csv", "cholesky_h100_job2415825.csv"], "mp", "mp_f64"),
    ("GEMM", "A100", 1, ["gemm1_a100_job2415822.csv", "gemm1_a100_job2447354.csv"], "mp", "mp_f64"),
    ("GEMM", "H100", 1, ["gemm1_h100_job2415823.csv", "gemm1_h100_job2415828.csv"], "mp", "mp_f64"),
    ("GEMM", "A100", 2, ["gemm2_a100_job2447352.csv", "gemm2_a100_job2447353.csv"], "mp_bias", "mp_f64_bias"),
    ("GEMM", "H100", 2, ["gemm2_h100_job2388197_p1.csv", "gemm2_h100_job2388197_p2.csv"], "mp_bias", "mp_f64_bias"),
    # Target 1e-3, n = 32768, tile 4096, one GPU (Dec 8, frozen commit 2e98b199)
    ("Cholesky", "A100", 1, ["chol1e3_a100_job2842787.csv", "chol1e3_a100_job2842789.csv"], "mp", "mp_f64", ["0.001"]),
    ("Cholesky", "H100", 1, ["chol1e3_h100_job2842788.csv", "chol1e3_h100_job2842790.csv"], "mp", "mp_f64", ["0.001"]),
    ("GEMM", "A100", 1, ["gemm1e3_a100_job2842778.csv", "gemm1e3_a100_job2842782.csv"], "mp", "mp_f64", ["0.001"]),
    ("GEMM", "H100", 1, ["gemm1e3_h100_job2842779.csv", "gemm1e3_h100_job2842783.csv"], "mp", "mp_f64", ["0.001"]),
    # criterion=:product runs the recheck path; rerun on a0bb4caa after the flag 3 fix
    ("Cholesky, product criterion", "A100", 1, ["recheck1e3_a100_job2923680.csv", "recheck1e3_a100_job2923682.csv"], "mp_product", "mp_f64", ["0.001"]),
    ("Cholesky, product criterion", "H100", 1, ["recheck1e3_h100_job2923681.csv", "recheck1e3_h100_job2923683.csv"], "mp_product", "mp_f64", ["0.001"]),
]

# Static layout (`cholesky_mp_static!`): its own jobs, each with a same-driver F64 run in
# the same process; shown next to the Cholesky storage-criterion rows at n = 32768, tile 4096
STATIC = {gpu: [f for f in sorted(os.listdir(DATA)) if f.startswith(f"static_{gpu.lower()}_job")] for gpu in ("A100", "H100")}
static_ratio, static_res, static_commit = {}, {}, {}
for gpu, files in STATIC.items():
    for name in files:
        for (n, tile, a, v), r in load(name).items():
            s = load(name).get((n, tile, a, "mp_f64"))
            if v != "static" or not s or r["status"] != "ok" or s["status"] != "ok":
                continue
            key = (gpu, int(n), int(tile), ACC[a])
            static_ratio.setdefault(key, []).append(num(s["median_s"]) / num(r["median_s"]))
            static_res[key] = max(static_res.get(key, 0.0), num(r["residual_over_accuracy"]))
            static_commit[key] = commit(name)

rows = []  # one per (op, GPU, GPUs, n, tile, target)
for op, gpu, ngpu, files, mixed, same, *accs in GROUPS:
    procs = [load(f) for f in files]
    commits = sorted({commit(f) for f in files})
    keys = sorted({(k[0], k[1]) for p in procs for k in p}, key=lambda k: (int(k[0]), int(k[1])))
    for n, tile in keys:
        for a in (accs[0] if accs else ACCS):
            c = dict(op=op, gpu=gpu, ngpu=ngpu, n=int(n), tile=int(tile), target=ACC[a], commit=", ".join(commits),
                     speed=[], bytes=[], res=None, floor=[], frac_mixed=[], frac_f64=[])
            for p in procs:
                m, s, f64 = p.get((n, tile, a, mixed)), p.get((n, tile, a, same)), p.get((n, tile, "any", "f64"))
                if not m or not s or m["status"] != "ok" or s["status"] != "ok":
                    continue
                tm, ts = num(m["median_s"]), num(s["median_s"])
                c["speed"].append(ts / tm)
                c["res"] = num(m["residual_over_accuracy"])
                if ngpu > 1:
                    c["bytes"].append(num(m["gpu_gpu_MiB"]) / num(s["gpu_gpu_MiB"]))
                elif m.get("floor_s") and f64 and f64.get("floor_s"):
                    fm, ff = num(m["floor_s"]), num(f64["floor_s"])
                    c["floor"].append(ff / fm)
                    c["frac_mixed"].append(fm / tm)
                    c["frac_f64"].append(ff / ts)
            sk = (gpu, int(n), int(tile), ACC[a])
            c["static"] = static_ratio.get(sk, []) if op == "Cholesky" and ngpu == 1 else []
            if c["static"]:
                c["static_res"] = static_res[sk]
                c["commit"] += f"; static {static_commit[sk]}"
            rows.append(c)


def rng(v):
    if not v:
        return ""
    lo, hi = min(v), max(v)
    return f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}"


missing = sum(1 for r in rows if not r["speed"])
table = [[r["op"], r["gpu"], r["ngpu"], r["n"], r["tile"], r["target"], rng(r["speed"]),
          rng(r["static"]) or "–",
          "0" if r["ngpu"] == 1 else rng(r["bytes"]),
          f"{r['res']:.1e}" if r["res"] is not None else "missing",
          rng(r["floor"]) if r["ngpu"] == 1 else "see 1-GPU rows",
          f"{rng(r['frac_mixed'])} / {rng(r['frac_f64'])}" if r["ngpu"] == 1 else "",
          r["commit"],
          min(r["speed"]) if r["speed"] else None] for r in rows]
static_rows = [r for r in rows if r["static"]]
static_res_max = max((r["static_res"] for r in static_rows), default=None)
static_note = (f"; the static runs' residual / target is at most {static_res_max:.1e}." if static_res_max is not None else ".")

# ---- Figure 1: speed and floor speedup against tile size, n = 32768, one GPU ----
MARK = {"1e-4": "o", "1e-6": "s", "1e-8": "^"}
SHADE = {"1e-4": "0.0", "1e-6": "0.35", "1e-8": "0.6"}
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
for ax, (op, gpu) in zip(axes, [("Cholesky", "A100"), ("Cholesky", "H100"), ("GEMM", "A100"), ("GEMM", "H100")]):
    for t in ("1e-4", "1e-6", "1e-8"):
        sel = [r for r in rows if r["op"] == op and r["gpu"] == gpu and r["ngpu"] == 1 and r["n"] == 32768 and r["target"] == t]
        sel.sort(key=lambda r: r["tile"])
        x = [r["tile"] for r in sel]
        mid = [sum(r["speed"]) / len(r["speed"]) for r in sel]
        lo = [m - min(r["speed"]) for m, r in zip(mid, sel)]
        hi = [max(r["speed"]) - m for m, r in zip(mid, sel)]
        fl = [sum(r["floor"]) / len(r["floor"]) for r in sel]
        ax.errorbar(x, mid, yerr=[lo, hi], color=SHADE[t], marker=MARK[t], lw=1.5, capsize=3, label=f"speed, {t}")
        ax.plot(x, fl, color=SHADE[t], marker=MARK[t], mfc="white", ls="--", lw=1.2, label=f"floor, {t}")
    ax.axhline(1.0, color="0.75", lw=0.8)
    ax.set_xticks([2048, 4096])
    ax.set_xlim(1700, 4450)
    ax.set_title(f"{op}, {gpu}")
    ax.set_xlabel("tile size")
axes[0].set_ylabel("same-driver F64 time / mixed time")
axes[0].set_ylim(0.5, 1.8)
fig.suptitle("Speed vs tile size, n = 32768, one GPU", fontsize=11)
axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "speed_vs_tile.svg"))
plt.close(fig)

# ---- Figure 2: bias sweep ----
sweep = []
for b in ("0.5", "0.6", "0.75", "0.9", "1.0"):
    (r,) = load(f"sweep_bias{b}_job2388197.csv").values()
    with open(os.path.join(DATA, f"sweep_bias{b}_job2388197_trace.csv")) as f:
        (t,) = list(csv.DictReader(l for l in f if not l.startswith("#")))
    sweep.append(dict(bias=float(b), wall=num(r["median_s"]), c_mib=num(t["MiB_C"]), c_copies=int(t["copies_C"]),
                      total=num(r["gpu_gpu_MiB"])))
fig, ax = plt.subplots(figsize=(6, 3.2))
xb = [s["bias"] for s in sweep]
ax.plot(xb, [s["wall"] for s in sweep], color="0.0", marker="o", lw=1.5, label="wall time (s), left axis")
ax.set_ylabel("wall time (s)")
ax.set_xlabel("DATADEPS_LOCALITY_BIAS")
ax.set_ylim(0, 6)
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.plot(xb, [s["c_mib"] / 1024 for s in sweep], color="0.45", marker="s", mfc="white", ls="--", lw=1.5,
         label="C moved between GPUs (GiB), right axis")
ax2.set_ylabel("C moved between GPUs (GiB)")
ax2.set_ylim(0, 120)
ax.set_xticks(xb)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper right")
ax.set_title("Same-driver F64 GEMM, 2 x H100, n = 32768, tile 2048", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "bias_sweep.svg"))
plt.close(fig)

# ---- Figure 3: device memory per call (settled allocated bytes over the series' start) ----
with open(os.path.join(DATA, "i5diag_job2447342.log")) as f:
    log = f.read()
series = []
pat = re.compile(r"alloc call +(\d+) +after gc\+reclaim: allocated +([-+\d.]+) reserved +([-+\d.]+) +"
                 r"settled: allocated +([-+\d.]+) reserved +([-+\d.]+) reserved-but-free +([-+\d.]+)")
for blk in re.split(r"(?=^##### )", log, flags=re.M):
    m = re.match(r"##### series=(\w+) DAGGER_CUDA_TASK_POOL=(\d)", blk)
    if not m:
        continue
    calls = [(int(c[0]), float(c[3]), float(c[5])) for c in pat.findall(blk)]
    series.append(dict(name=m.group(1), pool=m.group(2), calls=calls))
with open(os.path.join(DATA, "i5_memory_per_call.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["series", "cuda_task_pool", "call", "allocated_MiB_over_start", "reserved_but_free_MiB"])
    for s in series:
        for c, alloc, free in s["calls"]:
            w.writerow([s["name"], s["pool"], c, alloc, free])


def slope(y):
    n = len(y)
    mx, my = (n - 1) / 2, sum(y) / n
    return sum((i - mx) * (v - my) for i, v in enumerate(y)) / sum((i - mx) ** 2 for i in range(n))


mem = []
for s in series:
    y = [c[1] for c in s["calls"]]
    mem.append(dict(name=s["name"], pool=s["pool"], slope=slope(y), slope2=slope(y[len(y) // 2:]),
                    rise=max(y[2:]) - y[1], free_lo=min(c[2] for c in s["calls"]), free_hi=max(c[2] for c in s["calls"])))
STYLE = {("float64", "1"): ("0.0", "-"), ("float64", "0"): ("0.0", "--"),
         ("mixed", "1"): ("0.55", "-"), ("mixed", "0"): ("0.55", "--")}
LABEL = {"float64": "Dagger F64 _chol!", "mixed": "cholesky_mp!"}
fig, ax = plt.subplots(figsize=(6, 3.2))
for s in series:
    col, ls = STYLE[(s["name"], s["pool"])]
    ax.plot([c[0] for c in s["calls"]], [c[1] for c in s["calls"]], color=col, ls=ls, lw=1.4,
            label=f"{LABEL[s['name']]}, task pool {'on' if s['pool'] == '1' else 'off'}")
ax.axhline(0, color="0.75", lw=0.8)
ax.set_xlabel("call")
ax.set_ylabel("allocated MiB over the series' start")
ax.set_title("One A100, n = 4096, tile 512, one process per series", fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "memory_per_call.svg"))
plt.close(fig)
free_lo = min(m["free_lo"] for m in mem)
free_hi = max(m["free_hi"] for m in mem)

# ---- H100 tile 2048 profile (nsys, job 2842775): rows of split.md ----
PROF_KEEP = ["wall (ms)", "BLAS kernels (ms)", "conversion kernels (ms)", "GPU busy, union (ms)",
             "GPU idle = wall - busy (ms)", "kernel launches", "median gap between consecutive kernels (us)",
             "gaps under 10 us: count, total (ms)", "gaps 10 us to 1 ms: count, total (ms)",
             "gaps over 1 ms: count, total (ms)", "largest gap (ms)"]
prof = {}
with open(os.path.join(DATA, "profile2048_h100_job2842775_split.md")) as f:
    for line in f:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] in PROF_KEEP:
            prof[cells[0]] = cells[1:]
assert len(prof) == len(PROF_KEEP), set(PROF_KEEP) - set(prof)
prof_rows = "\n".join(f"<tr><td class=l>{esc0(k)}</td><td>{prof[k][0]}</td><td>{prof[k][1]}</td></tr>" for k in PROF_KEEP)
pf = lambda k, i: float(prof[k][i].split(",")[-1])
idle_d = pf("GPU idle = wall - busy (ms)", 1) - pf("GPU idle = wall - busy (ms)", 0)
mid_d = pf("gaps 10 us to 1 ms: count, total (ms)", 1) - pf("gaps 10 us to 1 ms: count, total (ms)", 0)
big_d = pf("gaps over 1 ms: count, total (ms)", 1) - pf("gaps over 1 ms: count, total (ms)", 0)

# ---- Page ----
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


s0, s6 = sweep[0], sweep[1]
walls = [s["wall"] for s in sweep[1:]]
cs = [s["c_mib"] for s in sweep[1:]]
sweep_rows = "\n".join(
    f"<tr><td>{s['bias']}</td><td>{s['wall']:.3f}</td><td>{s['c_mib']:,.0f}</td><td>{s['c_copies']}</td><td>{s['total']:,.0f}</td></tr>"
    for s in sweep)
mem_rows = "\n".join(
    f"<tr><td class=l>{LABEL[m['name']]}</td><td class=l>{'on' if m['pool'] == '1' else 'off'}</td>"
    f"<td>{m['slope']:.2f}</td><td>{m['slope2']:.2f}</td><td>{m['rise']:.0f}</td></tr>" for m in mem)

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mixed-precision Cholesky and GEMM in Dagger: results, Dec 10 2026</title>
<style>
body{{margin:0 auto;max-width:1100px;padding:24px 16px 48px;font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#111;background:#fff}}
h1{{font-size:26px;line-height:1.2;margin:0 0 6px}}
h2{{font-size:20px;margin:36px 0 10px}}
p,li{{max-width:75ch}}
.sub{{color:#444;margin:0}}
table{{border-collapse:collapse;font-size:14px;margin:8px 0}}
th,td{{border-bottom:1px solid #ccc;padding:5px 8px;text-align:right;white-space:nowrap}}
th{{font-weight:600;vertical-align:bottom;white-space:normal}}
td.l,th.l{{text-align:left}}
#t th{{cursor:pointer}}
#t th[aria-sort]::after{{content:" \\2195";color:#888}}
.scroll{{overflow-x:auto}}
.filters{{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}}
.filters span{{margin-right:4px;color:#444}}
.filters button{{font:14px system-ui,sans-serif;min-height:36px;padding:0 12px;border:1px solid #888;background:#fff;color:#111;border-radius:4px;cursor:pointer}}
.filters button[aria-pressed=true]{{background:#111;color:#fff}}
img{{max-width:100%;height:auto;display:block;margin:12px 0 4px}}
.cap{{font-size:14px;color:#444;max-width:90ch}}
footer{{margin-top:40px;border-top:1px solid #ccc;padding-top:12px;font-size:13px;color:#444}}
code{{font-size:.92em}}
</style></head><body>
<h1>Mixed-precision Cholesky and GEMM in Dagger: results, Dec 10 2026</h1>
<p class="sub">Cholesky (n = 16384 and 32768) and GEMM (n = 32768), tiles 2048 and 4096, accuracy targets 1e-4, 1e-6 and 1e-8, plus 1e-3 at n = 32768, tile 4096, one GPU; lattice FP64/BF16/FP16; NVIDIA A100-SXM4-80GB and H100 80GB HBM3, one and two GPUs per run.</p>

<h2>Setup</h2>
<p>Same-driver Float64: <code>cholesky_mp!</code> or <code>gemm_mp!</code> with <code>lattice=(Float64,)</code>, same code as mixed, nothing demoted.<br>
Mixed vs same-driver F64: same-driver Float64 wall time divided by mixed wall time, both from the same process.<br>
Static vs same-driver F64: the same ratio for <code>cholesky_mp_static!</code>, which converts every off-diagonal tile to its planned type before the factorization (same precision map, storage criterion), from its own jobs with their own same-driver Float64 runs; Cholesky, n = 32768, tile 4096, one GPU. GEMM has no static variant: <code>gemm_mp!</code> already converts every demoted operand tile before any product.<br>
Product criterion: <code>cholesky_mp!(...; criterion=:product)</code>, which decides each tile's type when its <code>trsm</code> runs (the recheck path).<br>
Commit: the code each row ran. The Dec 2 rows ran a worktree of b6342cd5 plus the Step 5 patch, identical in <code>src/</code> and <code>ext/</code> to 2e98b199; the product-criterion rows were rerun on a0bb4caa, after the recheck path was changed to move only the chosen version of each tile; the static column ran a0bb4caa.<br>
Floor: the same kernels with the same precision map run in a plain CUDA.jl loop with no Dagger. Floor speedup is Float64 floor over mixed floor. Floor fraction is floor over wall.<br>
Bytes: mixed GPU-to-GPU traffic over Float64's. One GPU moves none.<br>
Each configuration: two Slurm jobs, each the median of 3 runs after a warm-up. Cells show the range over the two.<br>
Two-GPU GEMM ran at locality bias 0.75 for both variants and has no floor of its own.<br>
Residual: ‖A − LLᵀ‖<sub>F</sub>/‖A‖<sub>F</sub> for Cholesky and ‖C − AB‖<sub>F</sub>/(‖A‖<sub>F</sub>‖B‖<sub>F</sub>) for GEMM, divided by the target.</p>

<h2>Results table</h2>
<div class="filters" role="group" aria-label="Filter by operation"><span>Operation:</span>
<button data-k="op" data-v="" aria-pressed="true">all</button><button data-k="op" data-v="Cholesky" aria-pressed="false">Cholesky</button><button data-k="op" data-v="GEMM" aria-pressed="false">GEMM</button></div>
<div class="filters" role="group" aria-label="Filter by GPU"><span>GPU:</span>
<button data-k="gpu" data-v="" aria-pressed="true">all</button><button data-k="gpu" data-v="A100" aria-pressed="false">A100</button><button data-k="gpu" data-v="H100" aria-pressed="false">H100</button></div>
<div class="scroll"><table id="t"><thead><tr>
<th class="l" data-c="0">op</th><th class="l" data-c="1">GPU</th><th data-c="2">GPUs</th><th data-c="3">n</th><th data-c="4">tile</th><th data-c="5">target</th><th data-c="6">mixed vs same-driver F64</th><th data-c="7">static vs same-driver F64</th><th data-c="8">bytes</th><th data-c="9">residual / target</th><th data-c="10">floor speedup</th><th data-c="11">floor fraction, mixed / F64</th><th class="l" data-c="12">commit</th>
</tr></thead><tbody></tbody></table></div>
<p class="cap">{len(rows)} rows. Click a heading to sort; ranges sort by their lower end. Residual / target is the mixed run's{static_note}</p>

<img src="figures/speed_vs_tile.svg" alt="Speed and floor speedup against tile size for Cholesky and GEMM on the A100 and H100, n = 32768, one GPU">
<p class="cap">Speed (solid, with the range over the two processes) and floor speedup (dashed) against tile size, n = 32768, one GPU. The gray horizontal line is 1.0. Cholesky at n = 16384 and two-GPU GEMM are in the table only. Data: the one-GPU CSVs in <code>data/</code>.</p>

<h2>H100 tile 2048</h2>
<table><thead><tr><th class="l">one call, n = 32768, tile 2048, target 1e-6, one H100</th><th>same-driver F64</th><th>mixed</th></tr></thead><tbody>
{prof_rows}
</tbody></table>
<p>At tile 2048 on the H100, mixed Cholesky reaches 0.30–0.38 of its kernel floor and Float64 0.54–0.61 (n = 32768). In the profile (Nsight Systems, job 2842775), the mixed call has {idle_d:.0f} ms more time with no kernel running than the Float64 call, while its kernels take less time, conversions included ({prof["conversion kernels (ms)"][1]} ms). Gaps of 10 µs to 1 ms between kernels add {mid_d:.0f} ms and gaps over 1 ms add {big_d:.0f} ms. The difference in floor fraction is in the time between kernels, not in the kernels. The split script is <code>benchmark/nsys_trace_split.py</code>.</p>

<h2>Two-GPU bias sweep</h2>
<table><thead><tr><th>bias</th><th>wall (s)</th><th>C moved between GPUs (MiB)</th><th>C copies</th><th>all GPU-to-GPU bytes (MiB)</th></tr></thead><tbody>
{sweep_rows}
</tbody></table>
<img src="figures/bias_sweep.svg" alt="Wall time and bytes of C moved against locality bias">
<p>At the default bias of 0.5 on two GPUs, a Float64 GEMM update whose A and B tiles are on both GPUs gives C's GPU and the rotation's pick the same score, 0.5 × 1.0 − 0.5 × 0.5 = 0.5 × 0.5 − 0 = 0.25 (<code>score = bias * locality - (1 - bias) * staleness</code>), and the comparison <code>score &gt; best_score</code> keeps the rotation's pick, so C is copied to the other GPU on about every second update. Raising the bias to 0.6 reduces the C traffic from {s0['c_mib']:,.0f} to {s6['c_mib']:,.0f} MiB and the wall time from {s0['wall']:.2f} to {s6['wall']:.2f} s, and from 0.6 to 1.0 the C traffic stays within {cs[0]:,.0f}–{max(cs):,.0f} MiB and the wall time within {min(walls):.2f}–{max(walls):.2f} s. A second tie I expected at 0.6 didn't show up; not checked yet. Details: <a href="https://github.com/riteshbhirud/Dagger.jl/blob/rb/mp-cholesky-v1/benchmark/scheduler-tiebreak-note.md">scheduler-tiebreak-note.md</a>. A patch that breaks the tie toward the space with more of the task's data, with a two-worker test: <a href="https://github.com/riteshbhirud/Dagger.jl/blob/rb/mp-cholesky-v1/benchmark/sched-tiebreak/0001-tiebreak.patch">0001-tiebreak.patch</a>, branch <a href="https://github.com/riteshbhirud/Dagger.jl/tree/rb/sched-tiebreak">rb/sched-tiebreak</a> (off <code>jps/dev</code>, not merged). The results above ran without it.</p>

<h2>Device memory per call</h2>
<table><thead><tr><th class="l">series (one A100, n = 4096, tile 512, 60 calls)</th><th class="l">CUDA task pool</th><th>slope, all calls (MiB/call)</th><th>slope, calls 31–60 (MiB/call)</th><th>largest rise over call 2 (MiB)</th></tr></thead><tbody>
{mem_rows}
</tbody></table>
<img src="figures/memory_per_call.svg" alt="Allocated device memory against call number for four series">
<p>The growth is in allocated bytes; memory the CUDA pool reserved but left free stayed between {free_lo:.0f} and {free_hi:.0f} MiB and is not counted. The mixed-precision buffer pool held zero buffers in use after every call. A heap snapshot of each task-pool-on process after its 60th call finds 36 Float64 tiles alive in the Float64 process and 22 in the mixed one; 32 and 18 of them are held through tasks registered in <code>Sch.ERRORMONITOR_TRACKED</code>: an idle task keeps the arguments of the last task it ran in a stack frame while it waits for the next one, and 3 in each process are held by CUDA task-pool workers. 32 tiles are 64 MiB and 18 are 36 MiB; 30 s after the last call the same two processes held 46 and 28 MiB more than after call 2. The buffer pool, MemPool's datastore and the Thunk pool are ruled out. Details: <a href="https://github.com/riteshbhirud/Dagger.jl/blob/rb/mp-cholesky-v1/benchmark/i5-note.md">i5-note.md</a>; the reproducer is <code>benchmark/mp_gpu_i5_diag.jl</code>.</p>

<script>
{{
const D={json.dumps(table)};
const tb=document.querySelector('#t tbody');
const f={{op:'',gpu:''}};
let sc=null,dir=1;
const sortKey=(r,c)=>c===6?(r[13]??-1):(c===2||c===3||c===4)?r[c]:(c===7||c===8||c===9||c===10||c===11)?(parseFloat(r[c])||-1):String(r[c]);
const show=()=>{{
  let v=D.filter(r=>(!f.op||r[0].startsWith(f.op))&&(!f.gpu||r[1]===f.gpu));
  if(sc!==null)v=[...v].sort((a,b)=>{{const x=sortKey(a,sc),y=sortKey(b,sc);return (x<y?-1:x>y?1:0)*dir;}});
  tb.innerHTML=v.map(r=>'<tr>'+r.slice(0,13).map((c,i)=>'<td'+(i<2||i===12?' class=l':'')+'>'+String(c).replace(/[&<>]/g,m=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[m]))+'</td>').join('')+'</tr>').join('');
}};
document.querySelectorAll('#t th').forEach(th=>{{th.setAttribute('aria-sort','none');th.addEventListener('click',()=>{{const c=+th.dataset.c;dir=(sc===c)?-dir:1;sc=c;show();}});}});
document.querySelectorAll('.filters button').forEach(b=>b.addEventListener('click',()=>{{
  f[b.dataset.k]=b.dataset.v;
  document.querySelectorAll('.filters button[data-k="'+b.dataset.k+'"]').forEach(x=>x.setAttribute('aria-pressed',x===b));
  show();}}));
show();
}}
</script>
</body></html>
"""
with open(os.path.join(HERE, "index.html"), "w") as f:
    f.write(page)
print(f"index.html: {len(rows)} rows, {missing} missing; sweep {[(s['bias'], s['wall'], s['c_mib']) for s in sweep]}")
print("memory:", [(m["name"], m["pool"], round(m["slope"], 2), round(m["slope2"], 2), round(m["rise"])) for m in mem], "free", free_lo, free_hi)
