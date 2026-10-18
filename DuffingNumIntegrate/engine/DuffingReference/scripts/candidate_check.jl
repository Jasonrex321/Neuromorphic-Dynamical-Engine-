using DuffingReference, Serialization, JSON3, SHA, Dates
const DR = DuffingReference

function main(parent, output)
    DR.require_ieee()
    setprecision(BigFloat, 512)
    ispath(output) && error("Refusing existing output")
    mkpath(output)
    config = load_config(joinpath(@__DIR__, "..", "config", "training-pilot.toml"))
    validation = validation_config(config)
    rows = Dict{String,Any}[]
    for c in pilot_cases(config)
        path = joinpath(parent, "case-records", c.id * ".bin")
        original = deserialize(path)
        reference = original.reference
        pairs = reference.selected == 3 ? [(1, 2), (2, 3)] : [(3, 4), (4, 5)]
        DR.same_ivp(c, reference.levels[reference.selected].case) || error("Different effective IVP")
        current = DR.assemble_reference(c.id, reference.levels, reference.selected, pairs, validation)
        current.valid_last == reference.valid_last && current.disagreement == reference.disagreement ||
            error("Reference agreement changed")
        results = [simulate(c, solver_config(config, method)) for method in (:dp8, :irkgl16)]
        reports = [DR.validate_local(result, current, validation) for result in results]
        origins = DR.paired_origins(reports..., config.values["windows"])
        row = Dict("case_id"=>c.id, "reference_samples"=>current.valid_last,
            "valid_samples"=>Dict(string(r.method)=>r.valid_last for r in reports),
            "potential_paired_windows"=>length(origins), "status"=>isempty(origins) ? "FAIL" : "PASS",
            "source_record_sha256"=>DR.file_sha256(path))
        push!(rows, row)
        DR.write_json(joinpath(output, "candidate-coverage.json"), Dict("rows"=>rows,
            "status"=>length(rows) == 32 && all(r["status"] == "PASS" for r in rows) ? "PASS" : "UNVERIFIED",
            "scope"=>"Diagnostic production/reference agreement only. Sampling, qualification, repeats and release checks remain required."); replace_existing=true)
        println(c.id, " valid=", row["valid_samples"], " potential_windows=", length(origins)); flush(stdout)
        if length(rows) == 1
            measurement = @timed DR.write_raw(joinpath(output, "one-case-raw.h5"), results, reports, Dict(c.id=>current))
            DR.write_json(joinpath(output, "case-export-profile.json"), Dict("status"=>"PASS",
                "elapsed_seconds"=>measurement.time, "allocated_bytes"=>measurement.bytes,
                "gc_seconds"=>measurement.gctime, "file"=>measurement.value,
                "checksum_contract"=>"Original canonical JSON/little-endian SHA-256 bytes; dense-byte SHA path and streaming file hash"))
            println("Complete one-case export: ", measurement.time, " seconds"); flush(stdout)
        end
        GC.gc()
    end
end

length(ARGS) == 2 || error("Usage: candidate_check.jl PARENT OUTPUT")
main(abspath(ARGS[1]), abspath(ARGS[2]))
