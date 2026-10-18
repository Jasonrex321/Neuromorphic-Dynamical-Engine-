using DuffingReference, Serialization, SHA, JSON3, Statistics, Dates
const DR = DuffingReference

function checked_record(parent, id)
    integrity = JSON3.read(read(joinpath(parent, "resume-integrity.json"), String))
    path = joinpath(parent, "case-records", id * ".bin")
    # The recovery inventory identifies its parent records, not rewritten copies.
    provenance = JSON3.read(read(joinpath(parent, "provenance.json"), String))
    if haskey(provenance, :resume)
        source_parent = String(provenance.resume.parent_directory)
        path = joinpath(source_parent, "case-records", id * ".bin")
    end
    expected = String(integrity.case_record_sha256[basename(path)])
    actual = open(path) do io
        bytes2hex(sha256(io))
    end
    actual == expected || error("Cached record checksum mismatch: $id")
    return deserialize(path), Dict("path"=>path, "sha256"=>actual)
end

function calibrate(parent, output)
    config = load_config(joinpath(parent, "configuration.toml"))
    vconfig = validation_config(config)
    cases = pilot_cases(config)
    rows = Dict{String,Any}[]
    inputs = Dict{String,Any}[]
    for id in ("a1_x1_v2_p2", "a2_x1_v2_p1")
        record, identity = checked_record(parent, id)
        push!(inputs, identity)
        c = only(filter(c -> c.id == id, cases))
        DR.same_ivp(c, record.reference.levels[record.reference.selected].case) || error("IVP mismatch")
        for tolerance in ("1e-13", "5e-14", "1e-14", "5e-15", "1e-15")
            absolute = string(parse(BigFloat, tolerance) / 100)
            solver = solver_config(config, :dp8; reltol=tolerance, abstol=absolute)
            simulate(c, solver) # Warm this concrete path.
            measured = [@timed(simulate(c, solver)) for _ in 1:5]
            result = last(measured).value
            report = DR.validate_local(result, record.reference, vconfig)
            row = Dict("case_id"=>id, "reltol"=>tolerance, "abstol"=>absolute,
                "solver_status"=>DR.status_name(result.status), "valid_samples"=>report.valid_last,
                "minimum_window_pass"=>report.valid_last >= 512,
                "median_solve_seconds"=>median(x.time for x in measured),
                "median_solve_allocated_bytes"=>median(x.bytes for x in measured),
                "validation"=>report)
            push!(rows, row)
            println(id, " rel=", tolerance, " valid=", report.valid_last, " median_ms=", row["median_solve_seconds"]*1000)
            flush(stdout)
        end
    end
    DR.write_json(joinpath(output, "dp8-calibration.json"), Dict("rows"=>rows,
        "inputs"=>inputs, "scope"=>"CALIBRATION_ONLY; five warmed Float64 solves; no reference integrations; unchanged scientific acceptance budgets"))
end

function profile_strings(record, output)
    rows = Dict{String,Any}[]
    for (index, level) in enumerate(record.reference.levels)
        bits = level.config.precision_bits
        for (component, values) in (("time", level.times), ("position", level.states[1, :]))
            GC.gc()
            formatting = @timed string.(values)
            strings = formatting.value
            reconstruct = @timed all(BigFloat(strings[i]; precision=bits) == values[i] for i in eachindex(values))
            reconstruct.value || error("Precision roundtrip failed")
            hashing = @timed DR.dataset_digest(strings)
            row = Dict("level"=>index, "component"=>component, "bits"=>bits, "values"=>length(values),
                "format_seconds"=>formatting.time, "format_allocated_bytes"=>formatting.bytes,
                "verify_seconds"=>reconstruct.time, "verify_allocated_bytes"=>reconstruct.bytes,
                "digest_seconds"=>hashing.time, "digest_allocated_bytes"=>hashing.bytes,
                "status"=>"PASS")
            push!(rows, row)
            println(JSON3.write(row)); flush(stdout)
        end
    end
    DR.write_json(joinpath(output, "precision-storage-profile.json"), Dict("rows"=>rows,
        "scope"=>"Actual production formatting/precision-reconstruction/digest helpers; one cached case; first-call compilation may be included"))
end

function main(parent, output)
    DR.require_ieee()
    setprecision(BigFloat, 512) # Set once before constructing any high-precision inputs.
    ispath(output) && error("Refusing existing output directory")
    mkpath(output)
    calibrate(parent, output)
    record, identity = checked_record(parent, "a1_x1_v1_p1")
    DR.write_json(joinpath(output, "profile-input.json"), identity)
    profile_strings(record, output)
    started = time()
    println("Profiling one complete original-schema case export"); flush(stdout)
    reports = record.reports
    result = @timed DR.write_raw(joinpath(output, "one-case-raw.h5"), record.results,
        reports, Dict(record.reference.case_id=>record.reference))
    println("Complete case export seconds=", result.time); flush(stdout)
    DR.write_json(joinpath(output, "case-export-profile.json"), Dict("elapsed_seconds"=>result.time,
        "allocated_bytes"=>result.bytes, "gc_seconds"=>result.gctime,
        "file"=>result.value, "wall_seconds"=>time()-started,
        "status"=>"PASS", "scope"=>"Complete one-case archive; reference ladder and disagreements; original storage helpers"))
end

length(ARGS) == 2 || error("Usage: targeted_diagnostics.jl PARENT OUTPUT")
main(abspath(ARGS[1]), abspath(ARGS[2]))
