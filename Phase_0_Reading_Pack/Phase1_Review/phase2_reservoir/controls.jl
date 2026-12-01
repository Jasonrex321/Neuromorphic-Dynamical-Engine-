
using Optim

const FREE = [2; collect(18:33)]
const FIXED = setdiff(1:35, FREE)
const ANCHOR = 1e-4
const CHECKPOINTS = (10, 25, 50, 100)

target_matrix(rows) = permutedims(reduce(hcat, (row.future for row in rows)))
matrix_rows(matrix) = [collect(row) for row in eachrow(matrix)]

function lag_matrix(rows, center, spread; next=false)
    matrix = zeros(length(rows), 18)
    for (i, row) in enumerate(rows)
        history = next ? vcat(row.history[2:end], row.future[1]) : row.history
        matrix[i, 1:16] .= (reverse(history) .- center) ./ spread
        phase = row.phase + (next ? MODEL_ANGLE : 0)
        matrix[i, 17:18] .= (cos(phase), sin(phase))
    end
    return matrix
end

function hidden_values(q, weights, bias)
    z = clamp.(q * weights' .+ transpose(bias), -40, 40)
    return 1 ./ (1 .+ exp.(-z))
end

function lift(q, basis)
    hidden = hidden_values(q, basis.weights, basis.bias)
    standardized = (hidden .- basis.center) ./ basis.spread
    return hcat(ones(size(q, 1)), q[:, 1:16], standardized, q[:, 17:18])
end

function fixed_dynamics()
    matrix = zeros(35, 35)
    matrix[1, 1] = 1
    for col in 3:17
        matrix[col - 1, col] = 1
    end
    c, s = cos(MODEL_ANGLE), sin(MODEL_ANGLE)
    matrix[34:35, 34:35] .= [c s; -s c]
    return matrix
end

function koopman_rollout(x, dynamics)
    result = Matrix{Float64}(undef, size(x, 1), HORIZON)
    for k in 1:HORIZON
        x = x * dynamics
        result[:, k] .= view(x, :, 2)
    end
    return result
end

function rollout_loss(fixed, initial, x, target)
    function evaluate(F, G, parameters)
        dynamics = copy(fixed)
        dynamics[:, FREE] .= reshape(parameters, 35, length(FREE))
        states = Vector{Matrix{Float64}}(undef, HORIZON + 1)
        states[1] = x
        residual = similar(target)
        for k in 1:HORIZON
            states[k + 1] = states[k] * dynamics
            residual[:, k] .= view(states[k + 1], :, 2) .- view(target, :, k)
        end
        displacement = parameters - initial
        if G !== nothing
            adjoint = zeros(size(x))
            gradient = reshape(G, 35, length(FREE))
            fill!(gradient, 0)
            for k in HORIZON:-1:1
                adjoint[:, 2] .+= (2 / length(target)) .* view(residual, :, k)
                gradient .+= states[k]' * view(adjoint, :, FREE)
                k > 1 && (adjoint = adjoint * dynamics')
            end
            G .+= 2ANCHOR .* displacement
        end
        return F === nothing ? nothing : mean(abs2, residual) + ANCHOR * sum(abs2, displacement)
    end
    return evaluate
end

function fit_controls(train, val, center, spread; optimize_rollout=true, diagnostics=false)
    archive = read_json(ARCHIVE)
    qtrain = lag_matrix(train, center, spread)
    qnext = lag_matrix(train, center, spread; next=true)
    qval = lag_matrix(val, center, spread)
    target = target_matrix(train)
    target_std = (target .- center) ./ spread
    models = NamedTuple[]
    fixed = fixed_dynamics()
    for draw in archive.featureDraws
        weights = permutedims(reduce(hcat, draw.weights))
        bias = Float64.(draw.biases)
        hidden = hidden_values(qtrain, weights, bias)
        basis = (; weights, bias, center=mean(hidden; dims=1),
            spread=max.(std(hidden; dims=1), 1e-8))
        x = lift(qtrain, basis)
        xn = lift(qnext, basis)
        xv = lift(qval, basis)
        isapprox(x * fixed[:, FIXED], xn[:, FIXED]; atol=1e-12, rtol=0) ||
            error("Koopman lag/phase invariant failed")
        steps = NamedTuple[]
        directs = NamedTuple[]
        for penalty in RIDGES
            dynamics = copy(fixed)
            dynamics[:, FREE] .= ridge(x, xn[:, FREE], penalty)
            metrics = score(koopman_rollout(xv, dynamics) .* spread .+ center, val).summary
            push!(steps, (; dynamics, penalty, metrics))
            readout = ridge(x, target, penalty)
            push!(directs, (; readout, penalty, metrics=score(xv * readout, val).summary))
        end
        direct = first(sort(directs; by=entry -> rank_score(entry.metrics)))
        step_fit = first(sort(steps; by=entry -> rank_score(entry.metrics)))
        push!(models, merge(direct, (; name="sigmoid_direct", seed=Int(draw.seed), basis)))
        if diagnostics
            push!(models, merge(step_fit, (; name="sigmoid_one_step", seed=Int(draw.seed), basis)))
        end
        initial = vec(step_fit.dynamics[:, FREE])
        small = 1:min(25, size(x, 1))
        objective = rollout_loss(fixed, initial, x[small, :], target_std[small, :])
        direction = normalize(randn(Xoshiro(823), length(initial)))
        point = initial .+ 1e-3 .* direction
        gradient = similar(initial)
        objective(nothing, gradient, point)
        numeric = (objective(true, nothing, point + 1e-6direction) -
            objective(true, nothing, point - 1e-6direction)) / 2e-6
        gradient_error = abs(numeric - dot(gradient, direction)) / max(1, abs(numeric))
        gradient_error < 1e-6 || error("Koopman gradient check failed: $gradient_error")
        optimize_rollout || continue
        objective = rollout_loss(fixed, initial, x, target_std)
        result = Optim.optimize(Optim.NLSolversBase.only_fg!(objective), initial, Optim.LBFGS(),
            Optim.Options(iterations=100, store_trace=true, extended_trace=true))
        trace = Optim.trace(result)
        candidates = NamedTuple[]
        for checkpoint in CHECKPOINTS
            trace_index = min(checkpoint + 1, length(trace))
            point = trace[trace_index]
            dynamics = copy(fixed)
            dynamics[:, FREE] .= reshape(point.metadata["x"], 35, length(FREE))
            metrics = score(koopman_rollout(xv, dynamics) .* spread .+ center, val).summary
            push!(candidates, (; dynamics, metrics, checkpoint, achieved=point.iteration,
                loss=point.value))
        end
        selected = first(sort(candidates; by=entry -> rank_score(entry.metrics)))
        selected.loss < first(trace).value || error("Koopman rollout objective did not decrease")
        push!(models, merge(selected, (; name="sigmoid_koopman", seed=Int(draw.seed), basis,
            penalty=step_fit.penalty, gradient_error, initial_loss=first(trace).value,
            checkpoints=[(; c.checkpoint, c.achieved, c.loss, c.metrics) for c in candidates])))
        println("Sigmoid seed ", draw.seed, ", Koopman checkpoint ", selected.checkpoint)
    end
    return models
end

function control_prediction(model, rows, center, spread)
    x = lift(lag_matrix(rows, center, spread), model.basis)
    return model.name == "sigmoid_direct" ? x * model.readout :
        koopman_rollout(x, model.dynamics) .* spread .+ center
end

