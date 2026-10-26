# Markdown tables from a benchmark/mp_multigpu.jl CSV:
#   1. wall time, GPU busy and Datadeps bytes moved between GPUs, by element
#      type, for each variant
#   2. the cast-before-transfer delta: mp vs mp_cbt, paired by (n, tile,
#      accuracy) from the same run
#
#   julia benchmark/mp_multigpu_report.jl <mp_multigpu.csv> [out.md]
using Printf

csv = ARGS[1]
out = get(ARGS, 2, replace(csv, r"\.csv$" => "") * "_report.md")
lines = readlines(csv)
meta = filter(l -> startswith(l, "#"), lines)
hdr = split(first(filter(l -> startswith(l, "n,"), lines)), ',')
col(r, name) = r[findfirst(==(name), hdr)]
# The last column (transfers) contains spaces but no commas
rows = [split(l, ','; limit=length(hdr)) for l in lines if !startswith(l, "#") && !startswith(l, "n,")]

# "gpu_gpu:Float64=12x/96.0MiB host_gpu:Float16=..." -> Dict(eltype => MiB) for gpu_gpu
function gpu_gpu_by_type(s)
    d = Dict{String,Float64}()
    for m in eachmatch(r"gpu_gpu:([A-Za-z0-9]+)=\d+x/([0-9.]+)MiB", s)
        d[m[1]] = get(d, m[1], 0.0) + parse(Float64, m[2])
    end
    return d
end
fmt_types(d) = isempty(d) ? "—" : join(("$(k) $(round(v; digits=1))" for (k, v) in sort(collect(d); by=x -> -x[2])), ", ")
pf(x) = (v = tryparse(Float64, x); v === nothing ? NaN : v)
hascol(name) = name in hdr
colmaybe(r, name) = hascol(name) ? col(r, name) : ""

# GPU busy fractions from the deferred profiling pass (<csv>_busy.csv), if any
busy_csv = replace(csv, r"\.csv$" => "") * "_busy.csv"
busy = Dict{NTuple{4,String},String}()
if isfile(busy_csv)
    for l in readlines(busy_csv)[2:end]
        f = split(l, ',')
        length(f) == 6 && (busy[(f[1], f[2], f[3], f[4])] = f[6])
    end
end
function busy_frac(r)
    v = col(r, "gpu_busy_frac")
    isempty(v) && (v = get(busy, (col(r, "n"), col(r, "tile"), col(r, "accuracy"), col(r, "variant")), ""))
    return isempty(v) ? "—" : @sprintf("%.0f%%", 100 * pf(v))
end
spread(r) = hascol("gpu_gpu_MiB_min") ? "$(colmaybe(r, "gpu_gpu_MiB_min"))–$(colmaybe(r, "gpu_gpu_MiB_max"))" : "—"

io = IOBuffer()
foreach(l -> println(io, "<!-- ", lstrip(l, ['#', ' ']), " -->"), meta)
println(io, "## Wall time, GPU busy, and bytes moved between GPUs\n")
println(io, "| n | tile | accuracy | variant | median (s) | speedup vs f64 | GPU busy (of NGPU × wall) | GPU→GPU MiB | min–max over runs | of which Float64 | lower precision | by element type (MiB) | residual / accuracy |")
println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows
    println(io, "| ", join((col(r, "n"), col(r, "tile"), col(r, "accuracy"), col(r, "variant"),
                           col(r, "median_s"), col(r, "speedup_vs_f64"),
                           busy_frac(r),
                           col(r, "gpu_gpu_MiB"), spread(r), col(r, "gpu_gpu_f64_MiB"), col(r, "gpu_gpu_lowprec_MiB"),
                           fmt_types(gpu_gpu_by_type(col(r, "transfers"))),
                           isempty(col(r, "residual_over_accuracy")) ? "—" : col(r, "residual_over_accuracy")), " | "), " |")
end

println(io, "\n## Cast before transfer: mp vs mp_cbt (same run)\n")
println(io, "| n | tile | accuracy | GPU→GPU MiB mp | mp_cbt | Δ bytes | Float64 MiB mp → mp_cbt | time mp (s) | mp_cbt (s) | Δ time | residual / accuracy mp → mp_cbt |")
println(io, "|---|---|---|---|---|---|---|---|---|---|---|")
key(r) = (col(r, "n"), col(r, "tile"), col(r, "accuracy"))
byvar = Dict((key(r), col(r, "variant")) => r for r in rows)
for r in rows
    col(r, "variant") == "mp" || continue
    c = get(byvar, (key(r), "mp_cbt"), nothing)
    c === nothing && continue
    b0, b1 = pf(col(r, "gpu_gpu_MiB")), pf(col(c, "gpu_gpu_MiB"))
    t0, t1 = pf(col(r, "median_s")), pf(col(c, "median_s"))
    println(io, "| ", join((key(r)..., @sprintf("%.1f", b0), @sprintf("%.1f", b1),
                           b0 > 0 ? @sprintf("%+.1f%%", 100 * (b1 - b0) / b0) : "—",
                           "$(col(r, "gpu_gpu_f64_MiB")) → $(col(c, "gpu_gpu_f64_MiB"))",
                           @sprintf("%.3f", t0), @sprintf("%.3f", t1), @sprintf("%+.1f%%", 100 * (t1 - t0) / t0),
                           "$(col(r, "residual_over_accuracy")) → $(col(c, "residual_over_accuracy"))"), " | "), " |")
end
residuals = filter(l -> startswith(l, "# residual"), meta)
isempty(residuals) || (println(io, "\nResiduals computed once for large n:\n"); foreach(l -> println(io, "- ", lstrip(l, ['#', ' '])), residuals))
write(out, take!(io))
println("wrote ", out)
