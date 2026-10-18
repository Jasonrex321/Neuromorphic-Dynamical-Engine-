function number(::Type{T}, token::AbstractString) where {T<:AbstractFloat}
    token == "pi/2" && return T(pi) / T(2)
    token == "pi/3" && return T(pi) / T(3)
    return parse(T, token)
end

function positive_token(token::AbstractString, name::String)
    value = parse(Float64, token)
    isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive"))
    return value
end

function load_config(path::AbstractString)
    values = TOML.parsefile(path)
    allowed = Dict(
        "pilot" => ["periods", "samples_per_period", "reference_samples_per_period", "alpha", "beta", "delta", "omega", "amplitudes", "x0", "v0", "phases"],
        "solver" => ["reltol", "abstol", "dp8_maxiters", "irk_maxiters", "irk_maxtrials"],
        "validation" => String.(fieldnames(ValidationConfig)),
        "windows" => ["history", "forecast", "stride", "split_seed"],
        "benchmark" => ["reltols", "samples"],
        "release" => ["minimum_cases", "minimum_windows_per_case", "output"])
    values["schema_version"] == 1 || throw(ArgumentError("Unsupported configuration schema"))
    Set(keys(values)) == Set(vcat(["schema_version"], collect(keys(allowed)))) ||
        throw(ArgumentError("Unknown or missing configuration section"))
    for (section, names) in allowed
        optional = section == "solver" ? Set(["irkgl16_reltol", "irkgl16_abstol"]) : Set{String}()
        actual = Set(keys(values[section]))
        issubset(Set(names), actual) && issubset(actual, union(Set(names), optional)) ||
            throw(ArgumentError("Unknown or missing option in [$section]"))
    end
    for section in ("pilot", "windows", "benchmark", "release", "solver")
        for (key, value) in values[section]
            if value isa Integer && key != "split_seed"
                value > 0 || throw(ArgumentError("[$section] $key must be positive"))
            end
        end
    end
    p = values["pilot"]
    for key in ("amplitudes", "x0", "v0", "phases")
        !isempty(p[key]) || throw(ArgumentError("Pilot $key cannot be empty"))
        parsed = [number(Float64, token) for token in p[key]]
        all(isfinite, parsed) && length(unique(parsed)) == length(parsed) ||
            throw(ArgumentError("Pilot $key must contain distinct finite numerical values"))
    end
    values["windows"]["history"] + values["windows"]["forecast"] >= 6 ||
        throw(ArgumentError("Sampling reconstruction requires at least six samples per learning interval"))
    p["reference_samples_per_period"] == 8p["samples_per_period"] ||
        throw(ArgumentError("Reference sampling must be eight times production sampling"))
    p["samples_per_period"] >= 8 || throw(ArgumentError("At least eight samples/period required"))
    for token in values["benchmark"]["reltols"]
        positive_token(token, "benchmark reltol")
    end
    for key in ("reltol", "abstol", "irkgl16_reltol", "irkgl16_abstol")
        haskey(values["solver"], key) && positive_token(values["solver"][key], key)
    end
    for (key, token) in values["validation"]
        positive_token(token, key)
    end
    parse(Float64, values["validation"]["candidate_margin"]) < 1 ||
        throw(ArgumentError("candidate_margin must be less than one"))
    config = PipelineConfig(abspath(path), values, bytes2hex(SHA.sha256(read(path))))
    foreach(validate_case, pilot_cases(config))
    return config
end

function validation_config(config::PipelineConfig)
    values = config.values["validation"]
    return ValidationConfig(; (Symbol(key) => value for (key, value) in values)...)
end

function solver_config(config::PipelineConfig, method::Symbol; bits=53,
        reltol=nothing, abstol=nothing)
    s = config.values["solver"]
    method in (:dp8, :irkgl16, :vern9) || throw(ArgumentError("Unknown solver $method"))
    limit = method == :irkgl16 ? s["irk_maxiters"] : s["dp8_maxiters"]
    relative = isnothing(reltol) ? get(s, "$(method)_reltol", s["reltol"]) : reltol
    absolute = isnothing(abstol) ? get(s, "$(method)_abstol", s["abstol"]) : abstol
    return SolverConfig(method, bits, relative, absolute, limit, s["irk_maxtrials"])
end

function pilot_cases(config::PipelineConfig)
    p = config.values["pilot"]
    cases = DuffingCase{Float64}[]
    for (aidx, amplitude) in enumerate(p["amplitudes"])
        for (xidx, x0) in enumerate(p["x0"]), (vidx, v0) in enumerate(p["v0"]), (pidx, phase) in enumerate(p["phases"])
            parameters = DuffingParameters(number(Float64, p["alpha"]), number(Float64, p["beta"]),
                number(Float64, p["delta"]), number(Float64, amplitude),
                number(Float64, p["omega"]), number(Float64, phase))
            dt = (2pi / parameters.omega) / p["samples_per_period"]
            n = p["periods"] * p["samples_per_period"]
            times = [k * dt for k in 0:n]
            intended = Dict("alpha" => p["alpha"], "beta" => p["beta"], "delta" => p["delta"],
                "amplitude" => amplitude, "omega" => p["omega"], "phase" => phase,
                "x0" => x0, "v0" => v0)
            family = "x$(xidx)_v$(vidx)"
            push!(cases, DuffingCase("a$(aidx)_$(family)_p$(pidx)", "a$(aidx)", family,
                parameters, [number(Float64, x0), number(Float64, v0)], times, dt, intended, :production))
        end
    end
    return cases
end

function validate_case(c::DuffingCase)
    p = c.parameters
    all(isfinite, (p.alpha, p.beta, p.delta, p.amplitude, p.omega, p.phase)) ||
        throw(ArgumentError("Nonfinite physical parameter"))
    length(c.initial) == 2 || throw(ArgumentError("State ordering must be [x, v]"))
    all(isfinite, c.initial) || throw(ArgumentError("Nonfinite initial state"))
    length(c.times) >= 2 || throw(ArgumentError("At least two output times required"))
    all(isfinite, c.times) && all(>(zero(eltype(c.times))), diff(c.times)) ||
        throw(ArgumentError("Output times must be finite and strictly increasing"))
    first(c.times) == 0 || throw(ArgumentError("This contract requires t0=0"))
    isfinite(c.nominal_dt) && c.nominal_dt > 0 || throw(ArgumentError("Invalid sampling interval"))
    c.regime in (:production, :analytic) || throw(ArgumentError("Unknown physical regime"))
    p.delta >= 0 && p.amplitude >= 0 && p.omega > 0 || throw(ArgumentError("Invalid damping/forcing regime"))
    (c.regime == :production ? p.beta > 0 : p.beta >= 0) || throw(ArgumentError("Invalid cubic coefficient for regime"))
    return nothing
end

function split_assignments(cases; seed=20261016)
    families = sort!(unique([c.family for c in cases]))
    length(families) == 8 || throw(ArgumentError("Pilot split requires exactly eight initial-state families"))
    Random.shuffle!(Random.Xoshiro(seed), families)
    family_split = Dict(f => (i <= 6 ? "train" : i == 7 ? "validation" : "test") for (i, f) in enumerate(families))
    return Dict(c.id => family_split[c.family] for c in cases)
end

function representative_cases(cases)
    selected = DuffingCase{Float64}[]
    for preset in sort!(unique([c.preset for c in cases]))
        group = filter(c -> c.preset == preset, cases)
        push!(selected, first(group), last(group))
    end
    return selected
end
