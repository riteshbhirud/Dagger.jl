# Paper figures from a benchmark/mp_multigpu.jl CSV:
#   <prefix>_bytes.pdf  GPU-to-GPU bytes moved by Datadeps, stacked by element
#                       type, per variant
#   <prefix>_wall.pdf   median wall time per variant
# Each figure has one panel per (n, tile), for n in (16384, 32768) and tiles
# (1024, 2048). Mixed-precision variants are shown at one accuracy target
# (default 1e-6) in the bytes figure, and at every target in the wall-time
# figure. Float64 does not depend on the target.
#
#   julia --project=<env with CairoMakie> benchmark/multigpu-analysis.jl <mp_multigpu.csv> [prefix]
#
# Environment: MGPU_FIG_ACC (accuracy for the bytes figure, default 1e-6),
# MGPU_FIG_NS (16384,32768), MGPU_FIG_TILES (1024,2048), MGPU_FIG_PNG=1 (also
# write PNGs, for a quick look).
using CairoMakie

csv = ARGS[1]
prefix = get(ARGS, 2, replace(csv, r"\.csv$" => ""))
fig_acc = parse(Float64, get(ENV, "MGPU_FIG_ACC", "1e-6"))
ns = parse.(Int, split(get(ENV, "MGPU_FIG_NS", "16384,32768"), ','))
tiles = parse.(Int, split(get(ENV, "MGPU_FIG_TILES", "1024,2048"), ','))

lines = readlines(csv)
hdr = split(first(filter(l -> startswith(l, "n,"), lines)), ',')
rows = [split(l, ','; limit=length(hdr)) for l in lines if !isempty(l) && isdigit(l[1])]
col(r, name) = r[findfirst(==(name), hdr)]
host = (m = match(r"host=(\S+) gpus=(\d+) x (.*)$", first(filter(l -> occursin("gpus=", l), lines))); m === nothing ? "" : "$(m[2])× $(strip(m[3])) ($(m[1]))")

const VARIANT_ORDER = ["f64", "mp", "mp_cbt", "mp_recheck", "static"]
const VARIANT_LABEL = Dict("f64" => "Float64", "mp" => "mixed", "mp_cbt" => "mixed +\ncast-before-\ntransfer",
                           "mp_recheck" => "mixed +\nrecheck", "static" => "static\nlayout")
const TYPES = ["Float64", "Float32", "BFloat16", "Float16"]
const TYPE_COLOR = Dict("Float64" => :gray30, "Float32" => :steelblue, "BFloat16" => :darkorange, "Float16" => :seagreen)

# GPU-to-GPU MiB per element type, from the `transfers` column
function gpu_gpu_by_type(s)
    d = Dict{String,Float64}()
    for m in eachmatch(r"gpu_gpu:([A-Za-z0-9]+)=\d+x/([0-9.]+)MiB", s)
        d[m[1]] = get(d, m[1], 0.0) + parse(Float64, m[2])
    end
    return d
end
accval(r) = col(r, "accuracy") == "any" ? NaN : parse(Float64, col(r, "accuracy"))
select(n, bs, v, acc) = filter(r -> parse(Int, col(r, "n")) == n && parse(Int, col(r, "tile")) == bs &&
                                    col(r, "variant") == v && (v == "f64" || isapprox(accval(r), acc)), rows)
present(n, bs) = [v for v in VARIANT_ORDER if any(r -> parse(Int, col(r, "n")) == n && parse(Int, col(r, "tile")) == bs &&
                                                       col(r, "variant") == v, rows)]

# Figure 1: bytes moved, stacked by element type
fig = Figure(size=(1000, 760), fontsize=12)
for (i, n) in enumerate(ns), (j, bs) in enumerate(tiles)
    vs = present(n, bs)
    ax = Axis(fig[i, j]; title="n = $n, tile $bs", ylabel=j == 1 ? "GPU→GPU MiB moved" : "",
              xticks=(1:length(vs), [VARIANT_LABEL[v] for v in vs]))
    isempty(vs) && continue
    xs = Int[]; ys = Float64[]; grp = Int[]
    for (k, v) in enumerate(vs)
        rs = select(n, bs, v, fig_acc)
        d = isempty(rs) ? Dict{String,Float64}() : gpu_gpu_by_type(col(first(rs), "transfers"))
        for (t, T) in enumerate(TYPES)
            push!(xs, k); push!(ys, get(d, T, 0.0)); push!(grp, t)
        end
    end
    barplot!(ax, xs, ys; stack=grp, color=[TYPE_COLOR[TYPES[g]] for g in grp])
    ylims!(ax, low=0)
end
Legend(fig[length(ns) + 1, :], [PolyElement(color=TYPE_COLOR[T]) for T in TYPES], TYPES;
       orientation=:horizontal, tellheight=true, framevisible=false)
Label(fig[0, :], "Datadeps GPU-to-GPU traffic by element type (mixed variants at accuracy $(fig_acc))$(isempty(host) ? "" : ", " * host)";
      fontsize=13)
save(prefix * "_bytes.pdf", fig)
get(ENV, "MGPU_FIG_PNG", "0") == "1" && save(prefix * "_bytes.png", fig)

# Figure 2: median wall time, mixed variants at each accuracy
accs = sort(unique(filter(!isnan, accval.(rows))); rev=true)
acc_color = Dict(a => c for (a, c) in zip(accs, [:steelblue, :darkorange, :seagreen, :purple]))
fig2 = Figure(size=(1000, 760), fontsize=12)
for (i, n) in enumerate(ns), (j, bs) in enumerate(tiles)
    vs = present(n, bs)
    ax = Axis(fig2[i, j]; title="n = $n, tile $bs", ylabel=j == 1 ? "median wall time (s)" : "",
              xticks=(1:length(vs), [VARIANT_LABEL[v] for v in vs]))
    isempty(vs) && continue
    xs = Int[]; ys = Float64[]; dodge = Int[]; colors = Any[]
    for (k, v) in enumerate(vs)
        if v == "f64"
            rs = select(n, bs, v, NaN)
            isempty(rs) && continue
            # centred in its group
            push!(xs, k); push!(ys, parse(Float64, col(first(rs), "median_s"))); push!(dodge, max(1, cld(length(accs), 2))); push!(colors, :gray30)
        else
            for (q, a) in enumerate(accs)
                rs = select(n, bs, v, a)
                isempty(rs) && continue
                push!(xs, k); push!(ys, parse(Float64, col(first(rs), "median_s"))); push!(dodge, q); push!(colors, acc_color[a])
            end
        end
    end
    isempty(xs) || barplot!(ax, xs, ys; dodge=dodge, color=colors)
    ylims!(ax, low=0)
end
Legend(fig2[length(ns) + 1, :], [PolyElement(color=:gray30); [PolyElement(color=acc_color[a]) for a in accs]],
       ["Float64"; ["accuracy $(a)" for a in accs]]; orientation=:horizontal, tellheight=true, framevisible=false)
Label(fig2[0, :], "Tiled Cholesky wall time per variant$(isempty(host) ? "" : ", " * host)"; fontsize=13)
save(prefix * "_wall.pdf", fig2)
get(ENV, "MGPU_FIG_PNG", "0") == "1" && save(prefix * "_wall.png", fig2)
println("wrote ", prefix, "_bytes.pdf and ", prefix, "_wall.pdf")
