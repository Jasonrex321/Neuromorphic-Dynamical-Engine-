function package_source_audit()
    require_ieee()
    packages = Dict{String,Any}()
    names = ("SciMLBase", "DiffEqBase", "OrdinaryDiffEqCore", "RecursiveArrayTools",
        "OrdinaryDiffEqHighOrderRK", "IRKGaussLegendre", "OrdinaryDiffEqVerner", "DataInterpolations", "DSP")
    for name in names
        loaded = [mod for (id, mod) in Base.loaded_modules if id.name == name]
        isempty(loaded) && throw(ArgumentError("Required numerical dependency $name is not loaded"))
        root = Base.pkgdir(first(loaded))
        project = TOML.parsefile(joinpath(root, "Project.toml"))
        hashes, annotations, fusion = Dict{String,String}(), String[], String[]
        for (directory, _, files) in walkdir(joinpath(root, "src"))
            for file in files
                endswith(file, ".jl") || continue
                path = joinpath(directory, file)
                relative = replace(relpath(path, root), '\\' => '/')
                hashes[relative] = bytes2hex(SHA.sha256(read(path)))
                for (i, line) in enumerate(eachline(path))
                    occursin("@fastmath", line) && push!(annotations, "$relative:$i")
                    (occursin("@muladd", line) || occursin("muladd(", line)) && push!(fusion, "$relative:$i")
                end
            end
        end
        packages[name] = Dict("version" => project["version"], "source_hashes" => hashes,
            "fastmath_source_locations" => annotations, "fused_arithmetic_locations" => fusion,
            "fastmath_control" => "Julia --math-mode=ieee overrides declarations",
            "review_scope" => "Installed src inventory plus selected algorithm, coefficient, interpolation and common-control paths")
    end
    packages["IRKGaussLegendre"]["precision_limitation"] =
        "Generic principal coefficient tables use finite decimal approximations (~34 significant digits); BigFloat bits do not imply corresponding method accuracy. Empirical qualification remains mandatory."
    packages["IRKGaussLegendre"]["iteration_limit_semantics"] =
        "Installed 2.2.1 uses the configured fixed-point maxiters plus 10 on its first step; maxtrials limits adaptive acceptance attempts. These are not a total integration-step cap."
    ieee_probe = isnan(Base.FastMath.sub_fast(Inf, Inf))
    ieee_probe || error("IEEE-mode arithmetic probe failed")
    return Dict("status" => "PASS", "math_mode" => Int(Base.JLOptions().fast_math),
        "ieee_probe" => ieee_probe, "threads" => Threads.nthreads(), "packages" => packages,
        "limitations" => ["Source review is not formal verification of all transitive library code",
            "Saved-value accuracy is measured; no assumption that endpoint order equals interpolation order"])
end

function nonlinear_case(regime::Symbol, initial; duration=20.0, samples=2049)
    regime in (:conservative, :damped, :driven) || throw(ArgumentError("Unknown energy diagnostic"))
    p = DuffingParameters(1.0, 1.0, regime == :conservative ? 0.0 : 0.2,
        regime == :driven ? 0.3 : 0.0, 1.2, regime == :driven ? pi / 3 : 0.0)
    dt = duration / (samples - 1)
    return DuffingCase("energy_$(regime)", "diagnostic", string(initial), p,
        Float64.(initial), [k * dt for k in 0:(samples - 1)], dt,
        Dict("diagnostic" => string(regime)), :production)
end

function physical_qualification_local(config::PipelineConfig, bits::Int)
    require_ieee()
    T = bits == 53 ? Float64 : BigFloat
    bits == 53 || precision(BigFloat) == bits || error("Wrong physical-check worker precision")
    analytic_budget = parse(T, bits == 53 ? "1e-12" : "1e-18")
    energy_budget = parse(T, bits == 53 ? "1e-10" : "1e-18")
    rows = Dict{String,Any}[]
    for method in (:dp8, :irkgl16, :vern9)
        # Calibration evidence is preserved in artifacts/calibration-1: the IRK
        # saveat interpolant did not meet 1e-18 at the preliminary 1e-24 profile.
        tolerance = bits == 53 ? nothing : method == :irkgl16 ? "1e-30" : "1e-24"
        s = isnothing(tolerance) ? solver_config(config, method) :
            solver_config(config, method; bits, reltol=tolerance, abstol=tolerance)
        for kind in (:undamped, :damped, :driven, :equilibrium_minus, :equilibrium_zero, :equilibrium_plus)
            c = lift_case(analytic_case(kind), T)
            result = _simulate_local(c, s)
            error = analytic_error(result)
            push!(rows, Dict("method" => string(method), "bits" => bits,
                "test" => string(kind), "normalized_error" => string(error),
                "budget" => string(analytic_budget), "status" =>
                    result.status == PASS && error <= analytic_budget ? "PASS" : "FAIL",
                "reasons" => result.reasons))
        end
        for regime in (:conservative, :damped, :driven), initial in ([0.7, 0.2], [1.5, -0.5], [0.01, 0.0])
            c = lift_case(nonlinear_case(regime, initial), T)
            result = regime == :driven ? solve_work(c, s) : _simulate_local(c, s)
            error = T(Inf)
            if result.status == PASS
                energies = [energy(result.states[1, i], result.states[2, i], c.parameters) for i in axes(result.states, 2)]
                E0 = energy(c.initial[1], c.initial[2], c.parameters)
                if regime == :conservative
                    error = maximum(abs.(energies .- E0)) / (1 + abs(E0))
                elseif regime == :damped
                    error = max(zero(T), maximum(diff(energies))) / (1 + abs(E0))
                else
                    error = maximum(abs(energies[i] - E0 - result.states[3, i]) /
                        (1 + abs(E0) + abs(result.states[3, i])) for i in eachindex(energies))
                end
            end
            push!(rows, Dict("method" => string(method), "bits" => bits,
                "test" => "energy_$(regime)", "initial" => initial,
                "normalized_error" => string(error), "budget" => string(energy_budget),
                "status" => result.status == PASS && error <= energy_budget ? "PASS" : "FAIL",
                "reasons" => result.reasons,
                "diagnostic_only" => regime == :driven))
        end
    end
    return rows
end

function qualify(config::PipelineConfig; pool=nothing)
    isnothing(pool) && return with_workers(p -> qualify(config; pool=p))
    audit = package_source_audit()
    println("Qualification: Float64 analytic and energy checks")
    rows = physical_qualification_local(config, 53)
    println("Qualification: isolated BigFloat256 analytic and energy checks")
    append!(rows, remote_job(pool, 256, :qualify_big, config, 256))
    return Dict("status" => all(row["status"] == "PASS" for row in rows) ? "PASS" : "FAIL",
        "rows" => rows, "source_audit" => audit,
        "interpretation" => "Executed qualification; no claim of arbitrary precision or a rigorous global bound")
end
