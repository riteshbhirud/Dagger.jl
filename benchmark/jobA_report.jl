# Markdown report for a benchmark/jobA_cholesky.jl CSV (all passes), with the
# GPU busy pass merged in:
#   - every row with its kernel-only floor: Dagger's speedup over Float64 next
#     to the floor's, and the share of the floor's speedup Dagger achieves
#   - speedup at matched residual: against the fastest uniform-precision run
#     (Float64, Float32, Float64 emulated) whose residual is no worse
#
#   julia benchmark/jobA_report.jl <jobA_cholesky.csv> [out.md]
using Printf

csv = ARGS[1]
out = get(ARGS, 2, replace(csv, r"\.csv$" => "") * ".md")
lines = readlines(csv)
meta = filter(startswith("#"), lines)
hdr = split(first(filter(startswith("pass,"), lines)), ',')
rows = [split(l, ',') for l in lines if !startswith(l, "#") && !startswith(l, "pass,")]
col(r, name) = r[findfirst(==(name), hdr)]
num(s) = (v = tryparse(Float64, s); v === nothing ? NaN : v)
f(x, fmt) = isnan(x) ? "—" : Printf.format(Printf.Format(fmt), x)

busy = Dict{NTuple{5,String},Float64}()
bcsv = replace(csv, r"\.csv$" => "") * "_busy.csv"
if isfile(bcsv)
    for l in readlines(bcsv)[2:end]
        p = split(l, ',')
        length(p) == 7 && (busy[(p[1], p[2], p[3], p[4], p[5])] = num(p[7]))
    end
end

key(r) = (col(r, "n"), col(r, "tile"))
uniform = ("f64", "f32", "f64_emulated")
base = Dict{Tuple{String,String,String},Any}()   # (n, tile, variant) -> row, uniform variants
for r in rows
    col(r, "variant") in uniform && isempty(col(r, "median_s")) == false && (base[(key(r)..., col(r, "variant"))] = r)
end

io = IOBuffer()
foreach(l -> println(io, "<!-- ", lstrip(l, ['#', ' ']), " -->"), meta)
println(io, "## Every row against its kernel-only floor\n")
println(io, "Speedups are against Float64 at the same (n, tile). *Floor speedup* is the Float64 floor over this row's floor: what the hardware allows for this precision map. *Share* is Dagger's speedup over the floor's.\n")
println(io, "| pass | n | tile | accuracy | variant | wall (s) | vs f64 | floor (s) | floor speedup | share | floor / wall | GPU busy | tasks | overhead/task (µs) | conversions | residual / accuracy | tiles per precision | matched-residual baseline | speedup at matched residual |")
println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows
    v = col(r, "variant"); t = num(col(r, "median_s"))
    b64 = get(base, (key(r)..., "f64"), nothing)
    t64 = b64 === nothing ? NaN : num(col(b64, "median_s"))
    fl64 = b64 === nothing ? NaN : num(col(b64, "floor_s"))
    fl = num(col(r, "floor_s"))
    sp = t64 / t
    flsp = v == "f64" ? 1.0 : fl64 / fl
    share = sp / flsp
    # Fastest uniform-precision run whose residual is no worse than this row's
    res = num(col(r, "residual"))
    ref, tref = "—", NaN
    if !(v in uniform) && !isnan(res)
        for u in uniform
            b = get(base, (key(r)..., u), nothing)
            b === nothing && continue
            if num(col(b, "residual")) <= res && (isnan(tref) || num(col(b, "median_s")) < tref)
                ref, tref = u, num(col(b, "median_s"))
            end
        end
    end
    bz = get(busy, (col(r, "pass"), col(r, "n"), col(r, "tile"), col(r, "accuracy"), v), NaN)
    println(io, "| ", join((col(r, "pass"), col(r, "n"), col(r, "tile"), col(r, "accuracy"), v,
                           f(t, "%.3f"), f(sp, "%.2f×"), f(fl, "%.3f"), f(flsp, "%.2f×"), f(100share, "%.0f%%"),
                           f(num(col(r, "floor_over_wall")), "%.2f"), f(100bz, "%.0f%%"),
                           col(r, "tasks"), col(r, "overhead_us_per_task"), col(r, "conversions"),
                           isempty(col(r, "residual_over_accuracy")) ? col(r, "residual") : col(r, "residual_over_accuracy"),
                           col(r, "hist_lower"), ref, f(tref / t, "%.2f×"),
                           ), " | "), col(r, "status") == "ok" ? "" : " " * col(r, "status"), " |")
end
println(io, "\nFor uniform-precision rows the residual column is ‖A − LLᵀ‖_F/‖A‖_F itself; for mixed rows it is that over the accuracy target. `share` multiplies out as 100 × (vs f64) / (floor speedup).")
write(out, take!(io))
println("wrote ", out)
