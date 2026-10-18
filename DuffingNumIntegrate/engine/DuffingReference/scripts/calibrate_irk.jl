using DuffingReference

function main(directory)
    mkpath(directory)
    rows = Dict{String,Any}[]
    for tolerance in ("1e-13", "5e-14", "1e-15", "1e-16", "1e-17", "1e-18")
        absolute = string(parse(Float64, tolerance) / 100)
        for kind in (:undamped, :damped, :driven)
            c = analytic_case(kind)
            s = SolverConfig(method=:irkgl16, reltol=tolerance, abstol=absolute, maxiters=100)
            elapsed = @elapsed result = simulate(c, s)
            error = DuffingReference.analytic_error(result)
            push!(rows, Dict("profile" => "calibration_only", "method" => "irkgl16",
                "test" => string(kind), "reltol" => tolerance, "abstol" => absolute,
                "normalized_error" => error, "budget" => 1e-12,
                "status" => result.status == PASS && error <= 1e-12 ? "PASS" : "FAIL",
                "elapsed_including_first_compile" => elapsed,
                "statistics" => result.statistics, "reasons" => result.reasons))
            println(last(rows))
        end
    end
    DuffingReference.write_json(joinpath(directory, "irk-float64-calibration.json"),
        Dict("status" => "CALIBRATION_ONLY", "rows" => rows,
            "production_configuration_changed" => false))
end

main(only(ARGS))
