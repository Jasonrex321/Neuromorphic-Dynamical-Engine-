function same_ivp(a::DuffingCase, b::DuffingCase)
    return a.id == b.id && a.preset == b.preset && a.family == b.family && a.regime == b.regime &&
        a.initial == b.initial && a.nominal_dt == b.nominal_dt &&
        all(getfield(a.parameters, name) == getfield(b.parameters, name) for name in fieldnames(typeof(a.parameters)))
end

function validate_local(result::TrajectoryResult, reference::ReferenceBundle, config::ValidationConfig)
    reasons = copy(result.reasons)
    if result.case.id != reference.case_id
        throw(ArgumentError("Reference/candidate case identity mismatch"))
    end
    if result.status != PASS
        return ValidationReport(result.case.id, result.config.method, FAIL, 0,
            Dict{String,Any}("solver_status" => status_name(result.status)), reasons)
    end
    finest = reference.levels[reference.selected]
    same_ivp(result.case, finest.case) || throw(ArgumentError("Candidate and reference describe different effective initial-value problems"))
    scale = parse(BigFloat, config.state_scale)
    margin = parse(BigFloat, config.candidate_margin)
    absolute = zeros(BigFloat, 2)
    square_sum = zeros(BigFloat, 2)
    normalized = zeros(BigFloat, 2)
    counts = zeros(Int, 2)
    valid_last = 0
    active = true
    compared = 0
    milestones = Dict{String,Any}()
    samples_per_period = round(Int, (2pi / Float64(result.case.parameters.omega)) / Float64(result.case.nominal_dt))
    for (i, time) in enumerate(result.times)
        k = searchsortedfirst(finest.times, BigFloat(time))
        if k > reference.valid_last || k > length(finest.times) || finest.times[k] != time
            active = false
            break
        end
        compared += 1
        point_ratios = BigFloat[]
        for j in 1:2
            truth = finest.states[j, k]
            error = abs(BigFloat(result.states[j, i]) - truth)
            ratio = error / (scale * (1 + abs(truth)))
            absolute[j] = max(absolute[j], error)
            square_sum[j] += error^2
            counts[j] += 1
            normalized[j] = max(normalized[j], ratio)
            push!(point_ratios, ratio)
            active &= isfinite(ratio) && ratio <= margin
        end
        active && (valid_last = i)
        if samples_per_period > 0 && (i - 1) % samples_per_period == 0
            period = div(i - 1, samples_per_period)
            period in (1, 2, 5, 10) && (milestones[string(period)] = string.(point_ratios))
        end
    end
    metrics = Dict{String,Any}("maximum_absolute" => compared == 0 ? [nothing, nothing] : string.(absolute),
        "rms" => [counts[j] == 0 ? nothing : string(sqrt(square_sum[j] / counts[j])) for j in 1:2],
        "maximum_scaled_error" => compared == 0 ? [nothing, nothing] : string.(normalized), "compared_samples" => compared,
        "requested_samples" => length(result.times), "valid_samples" => valid_last,
        "verified_duration" => valid_last == 0 ? "0" : string(result.times[valid_last]),
        "scaled_error_at_periods" => milestones,
        "empirical_only" => true)
    complete = valid_last == length(result.times)
    complete || push!(reasons, "Samplewise acceptance ends at production sample $valid_last")
    return ValidationReport(result.case.id, result.config.method,
        complete ? PASS : UNVERIFIED, valid_last, metrics, reasons)
end

function validate(result::TrajectoryResult, reference::ReferenceBundle, config::ValidationConfig; pool=nothing)
    isnothing(pool) && return isolated_job(:validate, (result, reference, config))
    return remote_job(pool, 512, :validate, result, reference, config)
end

function window_origins(last_valid::Int, history::Int, forecast::Int, stride::Int)
    min(history, forecast, stride) > 0 || throw(ArgumentError("Window dimensions/stride must be positive"))
    # Returned origins are zero-based final observed indices, never target starts.
    last_valid < history + forecast && return Int[]
    return collect((history - 1):stride:(last_valid - forecast - 1))
end

function paired_origins(a::ValidationReport, b::ValidationReport, windows)
    a.case_id == b.case_id || throw(ArgumentError("Cannot pair different physical cases"))
    Set((a.method, b.method)) == Set((:dp8, :irkgl16)) || throw(ArgumentError("Paired windows require both distinct production methods"))
    return window_origins(min(a.valid_last, b.valid_last),
        windows["history"], windows["forecast"], windows["stride"])
end
