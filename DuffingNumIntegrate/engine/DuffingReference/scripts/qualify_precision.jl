using DuffingReference, JSON3

function main(directory)
    mkpath(directory)
    path = joinpath(directory, "precision-calibration.json")
    isfile(path) && error("Refusing to overwrite calibration evidence")
    rows = Dict{String,Any}[]
    setprecision(BigFloat, 256) do
        c = DuffingReference.lift_case(analytic_case(:driven), BigFloat)
        for tolerance in ("1e-24", "1e-30", "1e-36")
            s = SolverConfig(method=:irkgl16, precision_bits=256,
                reltol=tolerance, abstol=tolerance, maxiters=100)
            result = DuffingReference._simulate_local(c, s)
            error = DuffingReference.analytic_error(result)
            push!(rows, Dict("method" => "irkgl16", "bits" => 256,
                "tolerance" => tolerance, "saved_sample_error" => string(error),
                "budget" => "1e-18", "status" =>
                    result.status == PASS && error <= parse(BigFloat, "1e-18") ? "PASS" : "FAIL",
                "solver_status" => string(result.status), "reasons" => result.reasons))
            println(last(rows))
        end
    end
    DuffingReference.write_json(path, Dict("status" => "CALIBRATION_ONLY", "rows" => rows,
        "interpretation" => "Failed profiles are preserved; production tolerances and acceptance budgets are unchanged"))
end

main(only(ARGS))
