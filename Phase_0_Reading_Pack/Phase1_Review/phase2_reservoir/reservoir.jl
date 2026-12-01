
using LinearAlgebra, ReservoirComputing

const MODEL_ANGLE = 2π * STRIDE / 256

function qt_activation(z)
    energy = 0.1z
    isfinite(energy) || return NaN
    energy <= 0 && return 0.0
    energy == 1 && return 16 / 17
    q = sqrt(abs(energy - 1))
    ratio = (energy < 1 ? sinh(q / 2) : sin(q / 2)) / q
    return 4energy / (4energy + ratio^2)
end

function ridge(design, target, penalty; normalized=true)
    scale = normalized ? size(design, 1) : 1
    gram = Symmetric(design' * design + (scale * penalty) * I)
    return cholesky(gram) \ (design' * target)
end

cell_for(activation, input, units, leak) =
    ESNCell(input => units, activation; leak_coefficient=leak)

reservoir_step(cell, params, state, input) = first(first(cell((input, (state,)), params, (;))))

function mackey_run(activation, input_matrix, reservoir_matrix, data, horizon)
    units = size(reservoir_matrix, 1)
    cell = cell_for(activation, 2, units, 0.3)
    params = (; input_matrix, reservoir_matrix)
    state = zeros(units, 1)
    design = Matrix{Float64}(undef, 1900, units + 2)
    for t in 1:2000
        state = reservoir_step(cell, params, state, reshape([1.0, data[t]], 2, 1))
        t <= 100 && continue
        design[t - 100, :] .= vcat(1.0, data[t], vec(state))
    end
    readout = ridge(design, data[102:2001], 1e-8; normalized=false)
    position = data[2001]
    predictions = zeros(horizon)
    for t in eachindex(predictions)
        state = reservoir_step(cell, params, state, reshape([1.0, position], 2, 1))
        position = dot(readout, vcat(1.0, position, vec(state)))
        predictions[t] = position
    end
    return predictions
end

function reference_check(run)
    root = joinpath(@__DIR__, "reference")
    path = joinpath(root, "fixture.bin")
    metadata = read_json(joinpath(root, "fixture.json"))
    digest(path) == metadata.fixture_sha256 || error("Reference fixture hash mismatch")
    ENDIAN_BOM == 0x04030201 || error("The reference fixture uses little-endian Float64")
    input, weights, data, qt, tanh_reference = open(path) do io
        units, samples, horizon, schema = Int.(read!(io, zeros(UInt32, 4)))
        (units, samples, horizon, schema) == (1000, 10000, 2000, 1) ||
            error("Unexpected reference fixture shape")
        return read!(io, zeros(units, 2)), read!(io, zeros(units, units)),
            read!(io, zeros(samples)), read!(io, zeros(horizon)), read!(io, zeros(horizon))
    end
    mkl_path = get(ENV, "DUFFING_REFERENCE_MKL", "")
    isfile(mkl_path) || error("Set DUFFING_REFERENCE_MKL to the MKL DLL used to capture the fixture")
    by_activation = Dict()
    for (name, activation, expected) in (("qt", qt_activation, qt), ("tanh", tanh, tanh_reference))
        actual = if name == "qt"
            mackey_published_qt(mkl_path, input, weights, data, length(expected))
        else
            mackey_run(activation, input, weights, data, length(expected))
        end
        truth = data[2002:4001]
        mse(predictions, n) = mean(abs2, view(predictions, 1:n) .- view(truth, 1:n))
        first20 = maximum(abs, actual[1:20] .- expected[1:20])
        m500, m2000 = mse(actual, 500), mse(actual, 2000)
        e500, e2000 = mse(expected, 500), mse(expected, 2000)
        passed = first20 <= 1e-6 && isapprox(m500, e500; rtol=0.01) &&
            isapprox(m2000, e2000; rtol=0.01)
        by_activation[name] = (; first20, m500, m2000, e500, e2000, passed)
    end
    passed = by_activation["qt"].passed
    write_json(joinpath(run, "reference.json"), (; passed, by_activation, metadata, mkl_sha256=digest(mkl_path),
        source=source_hashes()))
    println(by_activation)
    passed || error("Published QT reference gate failed")
end

function initial_weights(seed)
    rng = Xoshiro(seed)
    units = 128
    input = rand(rng, units, 4) .- 0.5
    weights = (rand(rng, units, units) .- 0.5) .* (rand(rng, units, units) .< 0.10)
    return input, weights ./ maximum(abs, eigvals(weights))
end

function observations(rows, center, spread)
    inputs = zeros(4, length(rows), HISTORY)
    inputs[1, :, :] .= 1
    for (column, row) in enumerate(rows), k in 1:HISTORY
        phase = row.phase + (k - HISTORY) * MODEL_ANGLE
        inputs[2, column, k] = (row.history[k] - center) / spread
        inputs[3, column, k] = cos(phase)
        inputs[4, column, k] = sin(phase)
    end
    return inputs
end

function warm(cell, params, inputs)
    state = zeros(size(params.reservoir_matrix, 1), size(inputs, 2))
    for k in axes(inputs, 3)
        state = reservoir_step(cell, params, state, view(inputs, :, :, k))
    end
    return state
end

features(inputs, state) = Matrix(transpose(vcat(inputs, state)))

function esn_rollout(cell, params, state, current, readout, rows, center, spread)
    inputs = copy(current)
    result = Matrix{Float64}(undef, length(rows), HORIZON)
    for k in 1:HORIZON
        standardized = features(inputs, state) * readout
        result[:, k] .= standardized .* spread .+ center
        k == HORIZON && break
        for (column, row) in enumerate(rows)
            phase = row.phase + k * MODEL_ANGLE
            inputs[2, column] = standardized[column]
            inputs[3, column] = cos(phase)
            inputs[4, column] = sin(phase)
        end
        state = reservoir_step(cell, params, state, inputs)
    end
    return result
end



