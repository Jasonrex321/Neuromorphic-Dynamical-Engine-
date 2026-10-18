function prefix_case(c::DuffingCase, samples::Int)
    2 <= samples <= length(c.times) || throw(ArgumentError("Invalid benchmark prefix"))
    return DuffingCase(c.id, c.preset, c.family, c.parameters, copy(c.initial),
        copy(c.times[1:samples]), c.nominal_dt, copy(c.intended), c.regime)
end

function measured_solve(c, s, samples)
    warm = _simulate_local(c, s)
    warm.status == PASS || return (result=warm, measurement=nothing)
    benchmark = BenchmarkTools.@benchmarkable _simulate_local($c, $s) evals=1
    trial = BenchmarkTools.run(benchmark; samples=samples, evals=1, seconds=3600)
    estimate = Statistics.median(trial)
    measurement = Dict{String,Any}("median_seconds" => estimate.time / 1e9,
        "memory_bytes" => estimate.memory, "allocations" => estimate.allocs,
        "samples" => length(trial.times), "evals_per_sample" => 1,
        "output_sampling_included" => true, "warmup_excluded" => true)
    return (result=warm, measurement=measurement)
end

function benchmark_big_local(c, config, bits)
    Tcase = lift_case(c, BigFloat)
    rows = Dict{String,Any}[]
    for method in (:dp8, :irkgl16, :vern9)
        s = solver_config(config, method; bits, reltol="1e-24", abstol="1e-24")
        measured = measured_solve(Tcase, s, config.values["benchmark"]["samples"])
        push!(rows, Dict("case_id" => c.id, "method" => string(method), "bits" => bits,
            "status" => measured.result.status == PASS && !isnothing(measured.measurement) ? "PASS" : "FAIL",
            "measurement" => measured.measurement, "statistics" => measured.result.statistics,
            "reasons" => measured.result.reasons, "accuracy_claim" => "Profile only; qualification is reported separately"))
    end
    return rows
end

function benchmark_suite(cases, config::PipelineConfig; references=Dict(), pool=nothing)
    isnothing(pool) && return with_workers(p -> benchmark_suite(cases, config; references, pool=p))
    rows = Dict{String,Any}[]
    failures = String[]
    vconfig = validation_config(config)
    selected = representative_cases(cases)
    for c in selected
        println("Benchmark case ", c.id)
        reference = haskey(references, c.id) ? references[c.id] : build_reference(c, config; pool)
        for periods in (2, 10)
            count = min(length(c.times), periods * config.values["pilot"]["samples_per_period"] + 1)
            short = prefix_case(c, count)
            for method in (:dp8, :irkgl16)
                tolerances = copy(config.values["benchmark"]["reltols"])
                configured = solver_config(config, method)
                configured.reltol in tolerances || push!(tolerances, configured.reltol)
                for tolerance in tolerances
                absolute = string(parse(Float64, tolerance) / 100)
                s = solver_config(config, method; reltol=tolerance, abstol=absolute)
                measured = measured_solve(short, s, config.values["benchmark"]["samples"])
                report = validate(measured.result, reference, vconfig; pool)
                completed = measured.result.status == PASS && !isnothing(measured.measurement) &&
                    measured.measurement["samples"] == config.values["benchmark"]["samples"]
                row = Dict{String,Any}("case_id" => c.id, "method" => string(method), "bits" => 53,
                    "periods" => periods, "reltol" => tolerance, "abstol" => absolute,
                    "status" => completed ? "PASS" : "FAIL", "measurement" => measured.measurement,
                    "meets_accuracy" => report.valid_last == length(short.times),
                    "validation" => report, "statistics" => measured.result.statistics)
                push!(rows, row)
                completed || push!(failures, "Incomplete benchmark $(c.id)/$method/$periods/$tolerance")
                end
            end
        end
    end
    if !isempty(selected)
        c = prefix_case(first(selected), 2config.values["pilot"]["samples_per_period"] + 1)
        append!(rows, remote_job(pool, 256, :benchmark_big, c, config, 256))
    end
    return BenchmarkReport(rows, isempty(failures) && all(row["status"] == "PASS" for row in rows) ? PASS : FAIL, failures)
end
