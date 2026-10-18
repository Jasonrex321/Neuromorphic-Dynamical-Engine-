function dense_times(c::DuffingCase, factor=8)
    factor > 0 || throw(ArgumentError("Invalid refinement factor"))
    n = (length(c.times) - 1) * factor
    dt = c.nominal_dt / factor
    times = [k * dt for k in 0:n]
    times[1:factor:end] == c.times || throw(ArgumentError("Refinement must retain exact production timestamps"))
    return times
end

function reference_prefix(levels, selected, pairs, config)
    finest = levels[selected]
    disagreement = fill(BigFloat(Inf), size(finest.states))
    n = size(finest.states, 2)
    finest.status == PASS || return (0, disagreement)
    all(levels[a].status == PASS && levels[b].status == PASS &&
        levels[a].times == finest.times && levels[b].times == finest.times for (a, b) in pairs) ||
        return (0, disagreement)
    scale = parse(BigFloat, config.reference_scale)
    valid_last = 0
    still_valid = true
    for i in 1:n
        for j in 1:2
            disagreement[j, i] = maximum(abs(levels[a].states[j, i] - levels[b].states[j, i]) for (a, b) in pairs)
            still_valid &= disagreement[j, i] <= scale * (1 + abs(finest.states[j, i]))
        end
        still_valid && (valid_last = i)
    end
    return (valid_last, disagreement)
end

function assemble_reference(case_id, levels, selected, pairs, config)
    valid_last, disagreement = reference_prefix(levels, selected, pairs, config)
    complete = valid_last == length(levels[selected].times) && levels[selected].status == PASS
    reasons = String[]
    complete || push!(reasons, "Reference agreement ends at dense sample $valid_last; remaining samples are unverified")
    return ReferenceBundle(case_id, levels, selected, valid_last, disagreement,
        complete ? PASS : UNVERIFIED, reasons)
end

function build_reference(c::DuffingCase, config::PipelineConfig; pool=nothing)
    isnothing(pool) && return with_workers(p -> build_reference(c, config; pool=p))
    times = dense_times(c)
    levels = TrajectoryResult{BigFloat}[]
    for (bits, tolerance) in ((256, "1e-24"), (256, "1e-30"), (384, "1e-30"))
        s = solver_config(config, :vern9; bits, reltol=tolerance, abstol=tolerance)
        push!(levels, remote_job(pool, bits, :simulate, c, s, times))
    end
    validation = validation_config(config)
    reference = remote_job(pool, 512, :assemble_reference, c.id, levels, 3, [(1, 2), (2, 3)], validation)
    if reference.status != PASS && all(level.status == PASS for level in levels)
        for (bits, tolerance) in ((384, "1e-36"), (512, "1e-36"))
            s = solver_config(config, :vern9; bits, reltol=tolerance, abstol=tolerance)
            push!(levels, remote_job(pool, bits, :simulate, c, s, times))
        end
        reference = remote_job(pool, 512, :assemble_reference, c.id, levels, 5, [(3, 4), (4, 5)], validation)
    end
    return reference
end

function reference_crosscheck_local(candidate::TrajectoryResult, reference::ReferenceBundle, scale_token="1e-15")
    finest = reference.levels[reference.selected]
    n = min(reference.valid_last, length(candidate.times))
    compatible = candidate.status == PASS && candidate.case.id == reference.case_id &&
        same_ivp(candidate.case, finest.case) && candidate.times == finest.times
    maximum_error = BigFloat(0)
    last_good = 0
    valid = compatible
    scale = parse(BigFloat, scale_token)
    for i in 1:n
        for j in 1:2
            error = abs(candidate.states[j, i] - finest.states[j, i]) / (1 + abs(finest.states[j, i]))
            maximum_error = max(maximum_error, error)
            valid &= error <= scale
        end
        valid && (last_good = i)
    end
    return Dict("case_id" => candidate.case.id, "method" => string(candidate.config.method),
        "status" => compatible && n > 0 && last_good == n ? "PASS" : "FAIL",
        "valid_last" => last_good, "reference_valid_last" => reference.valid_last,
        "max_normalized_error" => n == 0 ? nothing : string(maximum_error), "reasons" => candidate.reasons)
end

function intended_sensitivity_local(c, reference, config)
    p = c.intended
    params = DuffingParameters((number(BigFloat, p[k]) for k in
        ("alpha", "beta", "delta", "amplitude", "omega", "phase"))...)
    finest = reference.levels[reference.selected]
    intended = DuffingCase(c.id, c.preset, c.family, params,
        [number(BigFloat, p["x0"]), number(BigFloat, p["v0"])],
        BigFloat.(c.times), BigFloat(c.nominal_dt), copy(p), :production)
    s = solver_config(config, :vern9; bits=precision(BigFloat), reltol="1e-30", abstol="1e-30")
    result = _simulate_local(intended, s)
    errors = BigFloat[]
    if result.status == PASS
        for (i, t) in enumerate(result.times)
            k = searchsortedfirst(finest.times, t)
            k <= reference.valid_last || break
            push!(errors, maximum(abs(result.states[j, i] - finest.states[j, k]) / (1 + abs(finest.states[j, k])) for j in 1:2))
        end
    end
    return Dict("status" => result.status == PASS && !isempty(errors) ? "PASS" : "UNVERIFIED", "case_id" => c.id,
        "max_normalized_input_sensitivity" => isempty(errors) ? nothing : string(maximum(errors)),
        "interpretation" => "Different intended-input IVP; not integration error", "reasons" => result.reasons)
end
