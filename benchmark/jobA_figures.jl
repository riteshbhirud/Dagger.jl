# Figures for a benchmark/jobA_cholesky.jl CSV:
#   <prefix>_speedup.pdf  speedup over Float64 of `mp` (Dagger) next to its
#                         kernel-only floor (the hardware ceiling), one panel
#                         per (n, lattice pass), one group per (tile, accuracy)
#   <prefix>_wall.pdf     wall time of every variant, per (n, tile), at each
#                         accuracy, lattice pass 1
#
#   julia --project=<env with CairoMakie> benchmark/jobA_figures.jl <jobA_cholesky.csv> [prefix]
# MGPU_FIG_PNG=1 also writes PNGs.
using CairoMakie

csv = ARGS[1]
prefix = get(ARGS, 2, replace(csv, r"\.csv$" => ""))
lines = readlines(csv)
hdr = split(first(filter(startswith("pass,"), lines)), ',')
rows = [split(l, ',') for l in lines if !startswith(l, "#") && !startswith(l, "pass,")]
col(r, name) = r[findfirst(==(name), hdr)]
num(s) = (v = tryparse(Float64, s); v === nothing ? NaN : v)
host = (m = match(r"host=(\S+) gpu=(.*?) driver", join(filter(startswith("#"), lines), " ")); m === nothing ? "" : "$(m[2]) ($(m[1]))")
ns = sort(unique(parse.(Int, col.(rows, "n"))))
passes = unique(col(r, "pass") for r in rows if col(r, "variant") == "mp")
find(n, bs, v; pass=nothing, acc=nothing) = filter(r -> parse(Int, col(r, "n")) == n && parse(Int, col(r, "tile")) == bs &&
    col(r, "variant") == v && (pass === nothing || col(r, "pass") == pass) && (acc === nothing || col(r, "accuracy") == acc), rows)

# Figure 1: Dagger speedup vs the floor's
fig = Figure(size=(1100, 360 * length(ns)), fontsize=12)
for (i, n) in enumerate(ns), (j, pass) in enumerate(passes)
    groups = String[]; xs = Int[]; ys = Float64[]; dodge = Int[]; colors = Symbol[]
    for r in filter(r -> parse(Int, col(r, "n")) == n && col(r, "variant") == "mp" && col(r, "pass") == pass, rows)
        bs = parse(Int, col(r, "tile"))
        b = find(n, bs, "f64")
        isempty(b) && continue
        t64, fl64 = num(col(b[1], "median_s")), num(col(b[1], "floor_s"))
        push!(groups, "$(bs)\n$(col(r, "accuracy"))"); k = length(groups)
        push!(xs, k, k); push!(dodge, 1, 2); push!(colors, :steelblue, :gray60)
        push!(ys, t64 / num(col(r, "median_s")), fl64 / num(col(r, "floor_s")))
    end
    ax = Axis(fig[i, j]; title="n = $n, lattice $pass", ylabel=j == 1 ? "speedup over Float64" : "",
              xticks=(1:length(groups), groups), xlabel="tile / accuracy")
    isempty(xs) || barplot!(ax, xs, ys; dodge, color=colors)
    hlines!(ax, [1.0]; color=:black, linestyle=:dash)
end
Legend(fig[length(ns) + 1, :], [PolyElement(color=:steelblue), PolyElement(color=:gray60)],
       ["Dagger (mixed)", "kernel-only floor (hardware ceiling)"]; orientation=:horizontal, tellheight=true, framevisible=false)
Label(fig[0, :], "Mixed-precision Cholesky speedup over Float64$(isempty(host) ? "" : ", " * host)"; fontsize=13)
save(prefix * "_speedup.pdf", fig)
get(ENV, "MGPU_FIG_PNG", "0") == "1" && save(prefix * "_speedup.png", fig)

# Figure 2: wall time of every variant (lattice pass 1), per (n, tile)
order = ["f64", "f64_emulated", "f32", "mp", "mp_recheck", "static"]
pass1 = isempty(passes) ? "" : passes[1]
tiles = sort(unique(parse.(Int, col.(rows, "tile"))))
accs = sort(unique(col(r, "accuracy") for r in rows if col(r, "accuracy") != "any"); by=s -> -parse(Float64, s))
acc_color = Dict(a => c for (a, c) in zip(accs, [:steelblue, :darkorange, :seagreen]))
fig2 = Figure(size=(1100, 340 * length(ns)), fontsize=12)
for (i, n) in enumerate(ns), (j, bs) in enumerate(tiles)
    vs = [v for v in order if any(r -> parse(Int, col(r, "n")) == n && parse(Int, col(r, "tile")) == bs && col(r, "variant") == v, rows)]
    ax = Axis(fig2[i, j]; title="n = $n, tile $bs", ylabel=j == 1 ? "median wall (s)" : "",
              xticks=(1:length(vs), vs), xticklabelrotation=0.5)
    xs = Int[]; ys = Float64[]; dodge = Int[]; colors = Symbol[]
    for (k, v) in enumerate(vs)
        if v in ("f64", "f32", "f64_emulated")
            rs = find(n, bs, v)
            isempty(rs) || (push!(xs, k); push!(ys, num(col(rs[1], "median_s"))); push!(dodge, 2); push!(colors, :gray30))
        else
            for (q, a) in enumerate(accs)
                rs = find(n, bs, v; pass=pass1, acc=a)
                isempty(rs) || (push!(xs, k); push!(ys, num(col(rs[1], "median_s"))); push!(dodge, q); push!(colors, acc_color[a]))
            end
        end
    end
    keep = .!isnan.(ys)
    any(keep) && barplot!(ax, xs[keep], ys[keep]; dodge=dodge[keep], color=colors[keep])
end
Legend(fig2[length(ns) + 1, :], [PolyElement(color=:gray30); [PolyElement(color=acc_color[a]) for a in accs]],
       ["uniform precision"; ["accuracy $a" for a in accs]]; orientation=:horizontal, tellheight=true, framevisible=false)
Label(fig2[0, :], "Tiled Cholesky wall time, lattice $pass1$(isempty(host) ? "" : ", " * host)"; fontsize=13)
save(prefix * "_wall.pdf", fig2)
get(ENV, "MGPU_FIG_PNG", "0") == "1" && save(prefix * "_wall.png", fig2)
println("wrote ", prefix, "_speedup.pdf and ", prefix, "_wall.pdf")
