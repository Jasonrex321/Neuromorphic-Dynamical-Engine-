
rate(values) = isempty(values) ? missing : mean(values)

function score(predictions, rows)
    size(predictions) == (length(rows), HORIZON) || error("Prediction shape mismatch")
    family = Dict{String,Vector{Int}}()
    invalid = [!all(isfinite, p) for p in eachrow(predictions)]
    errors = map(enumerate(rows)) do (i, row)
        push!(get!(Vector{Int}, family, row.id), i)
        invalid[i] || switches(view(predictions, i, :), row.history[end]) != row.event
    end
    miss, alarm = Dict{String,Float64}(), Dict{String,Float64}()
    left, right = Float64[], Float64[]
    for (id, indices) in family
        misses = [errors[i] for i in indices if rows[i].event]
        alarms = [errors[i] for i in indices if !rows[i].event]
        isempty(misses) || (miss[id] = mean(misses))
        isempty(alarms) || (alarm[id] = mean(alarms))
        for (rates, sign) in ((left, -1), (right, 1))
            directional = [errors[i] for i in indices if rows[i].event && rows[i].history[end] * sign > 0]
            isempty(directional) || push!(rates, mean(directional))
        end
    end
    isempty(miss) || isempty(alarm) ? error("Both switch classes are required") : nothing
    squared = Matrix{Float64}(undef, 0, HORIZON)
    for (_, indices) in sort!(collect(family); by=first)
        valid = filter(i -> !invalid[i], indices)
        isempty(valid) && continue
        family_mse = mean([[(predictions[i, k] - rows[i].future[k])^2 for k in 1:HORIZON]
            for i in valid])
        squared = vcat(squared, transpose(family_mse))
    end
    miss_rate = mean(miss[id] for id in sort!(collect(keys(miss))))
    alarm_rate = mean(alarm[id] for id in sort!(collect(keys(alarm))))
    # The RMSE excludes invalid windows, which remain errors in both classification metrics.
    rmse = isempty(squared) ? missing : sqrt(mean(squared))
    rmse_step = isempty(squared) ? fill(missing, HORIZON) : vec(sqrt.(mean(squared; dims=1)))
    summary = (; balanced_error=(miss_rate + alarm_rate) / 2, rmse, rmse_step,
        miss=miss_rate, false_alarm=alarm_rate, left_to_right_miss=rate(left),
        right_to_left_miss=rate(right), invalid=count(invalid), windows=length(rows))
    return (; summary, miss, alarm, invalid)
end

rank_score(s) = (s.balanced_error, coalesce(s.rmse, Inf))
average_field(scores, key) = any(s -> ismissing(getproperty(s, key)), scores) ? missing :
    mean(getproperty(s, key) for s in scores)

function mean_scores(scores)
    names = (:balanced_error, :rmse, :miss, :false_alarm, :left_to_right_miss, :right_to_left_miss)
    metrics = NamedTuple{names}(Tuple(average_field(scores, name) for name in names))
    rmse_step = [any(s -> ismissing(s.rmse_step[k]), scores) ? missing :
        mean(s.rmse_step[k] for s in scores) for k in 1:HORIZON]
    return merge(metrics, (; rmse_step, invalid=sum(s.invalid for s in scores),
        total_forecasts=sum(s.windows for s in scores)))
end

function paired_bootstrap(tanh_results, qt_results, rows)
    ids = sort!(collect(Set(row.id for row in rows)))
    function differences(field)
        baseline = [getproperty(result, field) for result in tanh_results]
        candidate = [getproperty(result, field) for result in qt_results]
        return [haskey(first(baseline), id) ?
            mean(b[id] - c[id] for (b, c) in zip(baseline, candidate)) : missing for id in ids]
    end
    miss = differences(:miss)
    alarm = differences(:alarm)
    estimate(m, a) = 50 * (mean(skipmissing(m)) + mean(skipmissing(a)))
    rng = Xoshiro(2026110799)
    estimates = Float64[]
    while length(estimates) < 5000
        draw = rand(rng, eachindex(ids), length(ids))
        m, a = view(miss, draw), view(alarm, draw)
        any(!ismissing, m) && any(!ismissing, a) && push!(estimates, estimate(m, a))
    end
    return (; gain_pp=estimate(miss, alarm), ci95_pp=quantile(estimates, [0.025, 0.975]),
        draws=length(estimates), families=length(ids), seed=2026110799)
end
