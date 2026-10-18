function spectral_fraction(values::Vector{Float64}, fs::Float64, cutoff::Float64, floor::Float64)
    centered = values .- Statistics.mean(values)
    variance = Statistics.mean(abs2, centered)
    variance <= floor && return (fraction=0.0, variance=variance, constant=true)
    periodogram = DSP.periodogram(centered; fs, window=DSP.hanning)
    total = sum(periodogram.power)
    isfinite(total) && total > 0 || throw(ArgumentError("Invalid spectral power"))
    high = sum(periodogram.power[periodogram.freq .> cutoff])
    return (fraction=high / total, variance=variance, constant=false)
end

function interval_reconstruction(finest, base_indices, times, i, start)
    nodes = start:(start + 5)
    errors = zeros(BigFloat, 2)
    for j in 1:2
        interpolation = DataInterpolations.LagrangeInterpolation(
            finest.states[j, base_indices[nodes]], times[nodes])
        for q in 1:7
            k = 8 * (i - 1) + q + 1
            truth = finest.states[j, k]
            error = abs(interpolation(finest.times[k]) - truth) / (1 + abs(truth))
            errors[j] = max(errors[j], error)
        end
    end
    return errors
end

function interpolation_intervals(reference::ReferenceBundle, base_count::Int)
    finest = reference.levels[reference.selected]
    base_count >= 6 || throw(ArgumentError("Six samples required for degree-five reconstruction"))
    count = min(base_count, fld(reference.valid_last - 1, 8) + 1)
    count >= 6 || throw(ArgumentError("Insufficient qualified dense reference"))
    base_indices = collect(1:8:(8 * (count - 1) + 1))
    times = finest.times[base_indices]
    intervals = zeros(BigFloat, 2, count - 1)
    for i in 1:(count - 1)
        start = clamp(i - 2, 1, count - 5)
        intervals[:, i] = interval_reconstruction(finest, base_indices, times, i, start)
    end
    return intervals
end

function sampling_windows_local(reference::ReferenceBundle, origins::Vector{Int}, windows, config::ValidationConfig)
    isempty(origins) && return SamplingReport[]
    finest = reference.levels[reference.selected]
    maximum_last = maximum(origins) + windows["forecast"] + 1
    intervals = interpolation_intervals(reference, maximum_last)
    base_indices = collect(1:8:(8 * (maximum_last - 1) + 1))
    base_times = finest.times[base_indices]
    last_dense = 8 * (maximum_last - 1) + 1
    values = Float64.(finest.states[:, 1:last_dense])
    conversion_error = maximum(abs(BigFloat(values[j, i]) - finest.states[j, i]) /
        (1 + abs(finest.states[j, i])) for j in 1:2, i in 1:last_dense)
    reports = SamplingReport[]
    for origin in origins
        first_index = origin - windows["history"] + 2
        last_index = origin + windows["forecast"] + 1
        first_dense = 8 * (first_index - 1) + 1
        last_window_dense = 8 * (last_index - 1) + 1
        # Clamp stencils to this learning interval, not a later/earlier window.
        # Interior intervals reuse cached values; only four boundary intervals differ.
        interior = (first_index + 2):(last_index - 3)
        reconstruction = [isempty(interior) ? BigFloat(0) : maximum(intervals[j, interior]) for j in 1:2]
        for i in unique([first_index, first_index + 1, last_index - 2, last_index - 1])
            start = clamp(i - 2, first_index, last_index - 5)
            boundary = interval_reconstruction(finest, base_indices, base_times, i, start)
            reconstruction = max.(reconstruction, boundary)
        end
        low_power, high_power, changes = Float64[], Float64[], Float64[]
        reasons = String[]
        for j in 1:2
            low = spectral_fraction(values[j, first_dense:2:last_window_dense],
                4 / Float64(finest.case.nominal_dt),
                0.4 / Float64(finest.case.nominal_dt), parse(Float64, config.variance_floor))
            high = spectral_fraction(values[j, first_dense:last_window_dense],
                8 / Float64(finest.case.nominal_dt),
                0.4 / Float64(finest.case.nominal_dt), parse(Float64, config.variance_floor))
            push!(low_power, low.fraction)
            push!(high_power, high.fraction)
            push!(changes, abs(low.fraction - high.fraction))
        end
        any(x > parse(BigFloat, config.sampling_scale) for x in reconstruction) &&
            push!(reasons, "Value-only sampling reconstruction exceeds its pilot budget")
        any(x > parse(Float64, config.spectral_fraction) for x in vcat(low_power, high_power)) &&
            push!(reasons, "High-frequency spectral fraction exceeds its pilot budget")
        any(x > parse(Float64, config.spectral_change) for x in changes) &&
            push!(reasons, "Spectral fraction is not stable between diagnostic grids")
        conversion_error <= parse(BigFloat, "1e-14") || push!(reasons, "Explicit diagnostic Float64 conversion exceeds 1e-14")
        metrics = Dict{String,Any}("reconstruction_normalized" => string.(reconstruction),
            "spectral_fraction_1024" => low_power, "spectral_fraction_2048" => high_power,
            "spectral_change" => changes, "diagnostic_conversion_error" => string(conversion_error),
            "origin_zero_based" => origin, "empirical_sampling_criterion" => true)
        push!(reports, SamplingReport(reference.case_id, first_index, last_index,
            isempty(reasons) ? PASS : FAIL, metrics, reasons))
    end
    return reports
end

function sampling_windows(reference, origins, windows, config; pool=nothing)
    isnothing(pool) && return isolated_job(:sampling, (reference, origins, windows, config))
    return remote_job(pool, 512, :sampling, reference, origins, windows, config)
end
