# Markdown report for a benchmark/jobB_gemm.csv (all passes), GPU busy merged
# in. One GPU: Dagger's speedup over Float64 next to the kernel-only floor's,
# and speedup at matched residual. Several GPUs: bytes moved between GPUs by
# element type, against Float64's.
#
#   julia benchmark/jobB_report.jl <jobB_gemm.csv> [out.md]
using Printf

csv = ARGS[1]
out = get(ARGS, 2, replace(csv, r"\.csv$" => "") * ".md")
lines = readlines(csv)
meta = filter(startswith("#"), lines)
hdr = split(first(filter(startswith("pass,"), lines)), ',')
rows = [split(l, ','; limit=length(hdr)) for l in lines if !startswith(l, "#") && !startswith(l, "pass,")]
col(r, name) = r[findfirst(==(name), hdr)]
num(s) = (v = tryparse(Float64, s); v === nothing ? NaN : v)
f(x, fmt) = isnan(x) ? "—" : Printf.format(Printf.Format(fmt), x)

busy = Dict{NTuple{5,String},Float64}()
bcsv = replace(csv, r"\.csv$" => "") * "_busy.csv"
isfile(bcsv) && for l in readlines(bcsv)[2:end]
    p = split(l, ','); length(p) == 7 && (busy[(p[1], p[2], p[3], p[4], p[5])] = num(p[7]))
end

key(r) = (col(r, "ngpu"), col(r, "n"), col(r, "tile"))
uniform = ("f64", "f32", "f64_emulated")
base = Dict((key(r)..., col(r, "variant")) => r for r in rows if col(r, "variant") in uniform && !isempty(col(r, "median_s")))
multi = any(r -> col(r, "ngpu") != "1", rows)

io = IOBuffer()
foreach(l -> println(io, "<!-- ", lstrip(l, ['#', ' ']), " -->"), meta)
println(io, "## Tiled GEMM: every row against Float64", multi ? "" : " and its kernel-only floor", "\n")
if multi
    println(io, "| pass | GPUs | n | tile | accuracy | variant | wall (s) | vs f64 | GPU→GPU MiB | vs f64 bytes | by element type (MiB) | tasks | residual / accuracy | tiles A | tiles B |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
else
    println(io, "| pass | n | tile | accuracy | variant | wall (s) | vs f64 | floor (s) | floor speedup | share | GPU busy | tasks | overhead/task (µs) | conversions | residual / accuracy | tiles A | tiles B | matched-residual baseline | speedup at matched residual |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
end
for r in rows
    v = col(r, "variant"); t = num(col(r, "median_s"))
    b64 = get(base, (key(r)..., "f64"), nothing)
    t64 = b64 === nothing ? NaN : num(col(b64, "median_s"))
    resacc = isempty(col(r, "residual_over_accuracy")) ? col(r, "residual") : col(r, "residual_over_accuracy")
    st = col(r, "status") == "ok" ? "" : " " * col(r, "status")
    if multi
        by64 = b64 === nothing ? NaN : num(col(b64, "gpu_gpu_MiB"))
        mib = num(col(r, "gpu_gpu_MiB"))
        println(io, "| ", join((col(r, "pass"), col(r, "ngpu"), col(r, "n"), col(r, "tile"), col(r, "accuracy"), v,
                               f(t, "%.3f"), f(t64 / t, "%.2f×"), f(mib, "%.1f"), f(mib / by64, "%.2f×"),
                               isempty(col(r, "gpu_gpu_by_type_MiB")) ? "—" : col(r, "gpu_gpu_by_type_MiB"),
                               col(r, "tasks"), resacc, col(r, "tilesA"), col(r, "tilesB")), " | "), st, " |")
    else
        fl64 = b64 === nothing ? NaN : num(col(b64, "floor_s"))
        fl = num(col(r, "floor_s"))
        sp = t64 / t; flsp = v == "f64" ? 1.0 : fl64 / fl
        res = num(col(r, "residual")); ref, tref = "—", NaN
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
                               f(t, "%.3f"), f(sp, "%.2f×"), f(fl, "%.3f"), f(flsp, "%.2f×"), f(100 * sp / flsp, "%.0f%%"),
                               f(100bz, "%.0f%%"), col(r, "tasks"), col(r, "overhead_us_per_task"), col(r, "conversions"),
                               resacc, col(r, "tilesA"), col(r, "tilesB"), ref, f(tref / t, "%.2f×")), " | "), st, " |")
    end
end
println(io, "\nResidual: ‖C − AB‖_F / (‖A‖_F ‖B‖_F), itself for uniform rows and over the accuracy target for mixed rows. Tiles A / B count tiles per lattice entry.")
write(out, take!(io))
println("wrote ", out)
