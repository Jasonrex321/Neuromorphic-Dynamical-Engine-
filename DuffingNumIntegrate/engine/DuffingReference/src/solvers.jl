function validate_solver(config::SolverConfig)
    config.method in (:dp8, :irkgl16, :vern9) || throw(ArgumentError("Unsupported solver $(config.method)"))
    config.precision_bits == 53 || config.precision_bits >= 128 ||
        throw(ArgumentError("Use Float64 (53 bits) or BigFloat at >=128 bits"))
    positive_token(config.reltol, "reltol")
    positive_token(config.abstol, "abstol")
    config.maxiters > 0 && config.maxtrials > 0 || throw(ArgumentError("Iteration/trial limits must be positive"))
    return nothing
end

"""Select only package-provided algorithms; no automatic method substitution."""
function algorithm(config::SolverConfig)
    config.method == :dp8 && return DP8()
    config.method == :vern9 && return Vern9()
    return IRKGL16(s=8, second_order_ode=false, simd=false, maxtrials=config.maxtrials)
end

function solve_problem(prob, config::SolverConfig, times)
    T = eltype(prob.u0)
    abstol, reltol = parse(T, config.abstol), parse(T, config.reltol)
    if config.method == :irkgl16
        # IRKGL16's kwargs... accepts unsupported keywords silently: never forward them.
        return solve(prob, algorithm(config); adaptive=true, saveat=times,
            save_everystep=false, abstol, reltol, maxiters=config.maxiters)
    end
    return solve(prob, algorithm(config); adaptive=true, saveat=times,
        save_everystep=false, dense=false, abstol, reltol, maxiters=config.maxiters)
end

function capture_solution(c::DuffingCase{T}, config, sol; expected_dimension=2) where T
    reasons = String[]
    successful_retcode(sol) || push!(reasons, "Unsuccessful return code: $(sol.retcode)")
    time_type_ok = eltype(sol.t) == T && (T != BigFloat || all(precision(t) == config.precision_bits for t in sol.t))
    time_type_ok || push!(reasons, "Solver changed timestamp type or precision")
    times = T.(sol.t)
    states = Matrix{T}(undef, expected_dimension, length(sol.u))
    dimensions_ok = all(length(u) == expected_dimension for u in sol.u)
    state_type_ok = all(eltype(u) == T && (T != BigFloat || all(precision(x) == config.precision_bits for x in u)) for u in sol.u)
    state_type_ok || push!(reasons, "Solver changed state type or precision")
    (!isempty(sol.u) && length(first(sol.u)) >= 2 && first(sol.u)[1:2] == c.initial) ||
        push!(reasons, "Returned initial state differs from the specified initial state")
    if dimensions_ok
        for (i, u) in enumerate(sol.u)
            states[:, i] = u
        end
    else
        push!(reasons, "Unexpected state dimensions")
        states = Matrix{T}(undef, expected_dimension, 0)
    end
    times == c.times || push!(reasons, "Returned sample grid differs from the requested grid")
    !isempty(times) && last(times) == last(c.times) || push!(reasons, "Requested final time was not reached")
    all(isfinite, times) && all(isfinite, states) || push!(reasons, "Nonfinite output")
    all(>(zero(T)), diff(times)) || push!(reasons, "Non-increasing returned times")
    statistics = Dict{String,Any}("retcode" => string(sol.retcode),
        "numeric_type" => string(T), "precision_bits" => config.precision_bits)
    for name in (:nf, :nf2, :naccept, :nreject, :nfpiter, :nsolve, :njacs)
        statistics[string(name)] = hasproperty(sol.stats, name) ? getproperty(sol.stats, name) : nothing
    end
    if !isempty(states)
        statistics["component_scales"] = [maximum(abs, states[j, :]) for j in axes(states, 1)]
    end
    return TrajectoryResult(c, config, times, states, isempty(reasons) ? PASS : FAIL, reasons, statistics)
end

function _simulate_local(c::DuffingCase{T}, config::SolverConfig) where T
    require_ieee()
    validate_case(c)
    validate_solver(config)
    if T == BigFloat
        precision(BigFloat) == config.precision_bits || throw(ArgumentError("BigFloat job must run inside its requested precision worker"))
        all(precision(x) == config.precision_bits for x in c.initial) || throw(ArgumentError("Initial state has the wrong precision"))
    elseif T != Float64 || config.precision_bits != 53
        throw(ArgumentError("Case numeric type and solver precision disagree"))
    end
    # The solver receives copies; input ownership is never aliased into an integrator.
    prob = ODEProblem(duffing!, copy(c.initial), (first(c.times), last(c.times)), c.parameters)
    try
        return capture_solution(c, config, solve_problem(prob, config, copy(c.times)))
    catch err
        statistics = Dict{String,Any}("exception_type" => string(typeof(err)),
            "trace" => sprint(showerror, err, catch_backtrace()))
        return TrajectoryResult(c, config, T[], Matrix{T}(undef, 2, 0), FAIL,
            [sprint(showerror, err)], statistics)
    end
end

"""IEEE mode overrides fast-math annotations in shared SciML error-control paths."""
function require_ieee()
    v"1.12" <= VERSION < v"1.13" || throw(ArgumentError("This baseline targets Julia 1.12.x"))
    Base.JLOptions().fast_math == 2 || throw(ArgumentError(
        "Scientific jobs require Julia --math-mode=ieee; package internals contain fast-math annotations"))
    Threads.nthreads() == 1 || throw(ArgumentError("Validated v1 jobs require --threads=1"))
    return nothing
end

"""Run a package-backed solve. BigFloat calculations are delegated to an isolated process."""
function simulate(c::DuffingCase, config::SolverConfig)
    validate_case(c)
    validate_solver(config)
    if config.precision_bits != 53
        return isolated_job(:simulate, (c, config); bits=config.precision_bits)
    end
    return _simulate_local(c, config)
end

function energy(x, v, p::DuffingParameters)
    return v^2 / 2 - p.alpha * x^2 / 2 + p.beta * x^4 / 4
end

"""Diagnostic-only augmented system; its extra state is never a production label."""
function work_duffing!(du, u, p::DuffingParameters, t)
    x, v = u[1], u[2]
    force = p.amplitude * cos(p.omega * t + p.phase)
    du[1] = v
    du[2] = -p.delta * v + p.alpha * x - p.beta * x^3 + force
    du[3] = -p.delta * v^2 + force * v
    return nothing
end

function solve_work(c::DuffingCase{T}, config::SolverConfig) where T
    prob = ODEProblem(work_duffing!, vcat(copy(c.initial), zero(T)),
        (first(c.times), last(c.times)), c.parameters)
    return capture_solution(c, config, solve_problem(prob, config, c.times); expected_dimension=3)
end
