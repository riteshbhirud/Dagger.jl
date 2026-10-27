# Figures for a benchmark/jobB_gemm.csv:
#   one GPU:  <prefix>_speedup.pdf  gemm_mp! speedup over Float64 next to its
#                                   kernel-only floor, per (n, lattice pass)
#   GPUs > 1: <prefix>_bytes.pdf    GPU-to-GPU bytes per variant, stacked by
#                                   element type, per (n, tile), each accuracy
#
#   julia --project=<env with CairoMakie> benchmark/jobB_figures.jl <jobB_gemm.csv> [prefix]
# MGPU_FIG_PNG=1 also writes PNGs.
using CairoMakie

csv = ARGS[1]
prefix = get(ARGS, 2, replace(csv, r"\.csv$" => ""))
lines = readlines(csv)
hdr = split(first(filter(startswith("pass,"), lines)), ',')
rows = [split(l, ','; limit=length(hdr)) for l in lines if !startswith(l, "#") && !startswith(l, "pass,")]
filter!(r -> !isempty(r[findfirst(==("median_s"), hdr)]), rows)
col(r, name) = r[findfirst(==(name), hdr)]
num(s) = (v = tryparse(Float64, s); v === nothing ? NaN : v)
host = (m = match(r"host=(\S+) gpu=(.*?) ngpu=(\d+)", join(filter(startswith("#"), lines), " ")); m === nothing ? "" : "$(m[3])× $(m[2]) ($(m[1]))")
ns = sort(unique(parse.(Int, col.(rows, "n"))))
png = get(ENV, "MGPU_FIG_PNG", "0") == "1"
find(n, bs, v) = filter(r -> parse(Int, col(r, "n")) == n && parse(Int, col(r, "tile")) == bs && col(r, "variant") == v, rows)

if all(r -> col(r, "ngpu") == "1", rows)
    passes = unique(col(r, "pass") for r in rows if col(r, "variant") == "mp")
    fig = Figure(size=(1100, 360 * length(ns)), fontsize=12)
    for (i, n) in enumerate(ns), (j, pass) in enumerate(passes)
        groups = String[]; xs = Int[]; ys = Float64[]; dodge = Int[]; colors = Symbol[]
        for r in filter(r -> parse(Int, col(r, "n")) == n && col(r, "variant") == "mp" && col(r, "pass") == pass, rows)
            bs = parse(Int, col(r, "tile")); b = find(n, bs, "f64")
            isempty(b) && continue
            push!(groups, "$(bs)\n$(col(r, "accuracy"))"); k = length(groups)
            push!(xs, k, k); push!(dodge, 1, 2); push!(colors, :steelblue, :gray60)
            push!(ys, num(col(b[1], "median_s")) / num(col(r, "median_s")), num(col(b[1], "floor_s")) / num(col(r, "floor_s")))
        end
        ax = Axis(fig[i, j]; title="n = $n, lattice $pass", ylabel=j == 1 ? "speedup over Float64" : "",
                  xticks=(1:length(groups), groups), xlabel="tile / accuracy")
        keep = .!isnan.(ys)
        any(keep) && barplot!(ax, xs[keep], ys[keep]; dodge=dodge[keep], color=colors[keep])
        hlines!(ax, [1.0]; color=:black, linestyle=:dash)
    end
    Legend(fig[length(ns) + 1, :], [PolyElement(color=:steelblue), PolyElement(color=:gray60)],
           ["Dagger (gemm_mp!)", "kernel-only floor (hardware ceiling)"]; orientation=:horizontal, tellheight=true, framevisible=false)
    Label(fig[0, :], "Mixed-precision GEMM speedup over Float64$(isempty(host) ? "" : ", " * host)"; fontsize=13)
    save(prefix * "_speedup.pdf", fig); png && save(prefix * "_speedup.png", fig)
    println("wrote ", prefix, "_speedup.pdf")
else
    types = ["Float64", "Float32", "BFloat16", "Float16"]
    tcolor = Dict("Float64" => :gray30, "Float32" => :steelblue, "BFloat16" => :darkorange, "Float16" => :seagreen)
    tiles = sort(unique(parse.(Int, col.(rows, "tile"))))
    fig = Figure(size=(1100, 380 * length(ns)), fontsize=12)
    for (i, n) in enumerate(ns), (j, bs) in enumerate(tiles)
        labels = String[]; xs = Int[]; ys = Float64[]; grp = Int[]
        for r in filter(r -> parse(Int, col(r, "n")) == n && parse(Int, col(r, "tile")) == bs && col(r, "variant") != "f32", rows)
            d = Dict(m[1] => parse(Float64, m[2]) for m in eachmatch(r"([A-Za-z0-9]+)=([0-9.]+)", col(r, "gpu_gpu_by_type_MiB")))
            push!(labels, col(r, "variant") * (col(r, "accuracy") == "any" ? "" : "\n" * col(r, "accuracy"))); k = length(labels)
            for (t, T) in enumerate(types)
                push!(xs, k); push!(ys, get(d, T, 0.0)); push!(grp, t)
            end
        end
        ax = Axis(fig[i, j]; title="n = $n, tile $bs", ylabel=j == 1 ? "GPU→GPU MiB moved" : "",
                  xticks=(1:length(labels), labels), xticklabelrotation=0.6)
        isempty(xs) || barplot!(ax, xs, ys; stack=grp, color=[tcolor[types[g]] for g in grp])
    end
    Legend(fig[length(ns) + 1, :], [PolyElement(color=tcolor[T]) for T in types], types;
           orientation=:horizontal, tellheight=true, framevisible=false)
    Label(fig[0, :], "GEMM: bytes moved between GPUs by element type$(isempty(host) ? "" : ", " * host)"; fontsize=13)
    save(prefix * "_bytes.pdf", fig); png && save(prefix * "_bytes.png", fig)
    println("wrote ", prefix, "_bytes.pdf")
end
