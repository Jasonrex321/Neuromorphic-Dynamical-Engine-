using DuffingReference

function main()
    case = analytic_case(:driven; duration=1.0, samples=65)
    passed = true
    for method in (:dp8, :irkgl16, :vern9)
        result = simulate(case, SolverConfig(method=method))
        error = DuffingReference.analytic_error(result)
        println("Float64 ", method, " ", result.status, " normalized_error=", error,
            " reasons=", result.reasons)
        passed &= result.status == PASS && error <= 1e-12
    end
    # This script is a dedicated serial process; there are no concurrent precision users.
    setprecision(BigFloat, 256) do
        high_case = DuffingReference.lift_case(case, BigFloat)
        for method in (:dp8, :irkgl16, :vern9)
            tolerance = method == :irkgl16 ? "1e-30" : "1e-24"
            config = SolverConfig(method=method, precision_bits=256,
                reltol=tolerance, abstol=tolerance,
                maxiters=method == :irkgl16 ? 100 : 10_000_000)
            result = DuffingReference._simulate_local(high_case, config)
            error = DuffingReference.analytic_error(result)
            println("BigFloat256 ", method, " ", result.status, " normalized_error=", error,
                " reasons=", result.reasons)
            passed &= result.status == PASS && error <= parse(BigFloat, "1e-18")
        end
    end
    passed || error("Solver smoke qualification failed")
end

main()
