
include("common.jl")
include("reservoir.jl")
include("reference_mkl.jl")
include("metrics.jl")
include("controls.jl")
using Serialization
require_runtime()
BLAS.set_num_threads(1)

const ACTIVATIONS = (("qt", qt_activation), ("tanh", tanh))
const RADII = (0.5, 0.9, 1.25)
const LEAKS = (0.3, 0.7)
const GAINS = (0.5, 1.0)

function checked_file(run, split; physics=false)
    manifest = read_json(joinpath(run, "dataset.json"))
    entry = manifest.partitions[Symbol(split)]
    path = joinpath(run, physics ? "$split-physics.json" : "$split.json")
    expected = physics ? entry.physics_sha256 : entry.sha256
    digest(path) == expected || error("$split dataset hash mismatch")
    return path, entry
end

function verified_windows(run, split)
    path, entry = checked_file(run, split)
    raw = read_json(path)
    String[row.id for row in raw] == String.(entry.ids) || error("Split ID mismatch")
    rows = windows(raw, split)
    split == "train" && return rows
    certificate = read_json(joinpath(run, "verification.json"))
    certificate.working_precision == 30 && certificate.amplitude == run_amplitude(run) ||
        error("Mathematica run configuration mismatch")
    certificate.verifier_sha256 == digest(joinpath(@__DIR__, "verify.wl")) ||
        error("Mathematica verifier source mismatch")
    proof = certificate.partitions[Symbol(split)]
    proof.sha256 == entry.sha256 && length(proof.rows) == length(raw) ||
        error("Mathematica proof does not cover $split")
    for (row, check) in zip(raw, proof.rows)
        check.id == row.id && check.labels_agree && check.max_difference <= 1e-6 ||
            error("Independent verification failed for $(row.id)")
        expected = fill(-1, length(origins(split)))
        for window in windows((row,), split)
            k = (window.origin - first(origins(split))) ÷ step(origins(split)) + 1
            expected[k] = Int(window.event)
        end
        check.labels == expected || error("Julia event/eligibility mismatch for $(row.id)")
    end
    if split == "test"
        sufficient(coverage(rows)) || error("Test coverage gate failed: $(coverage(rows))")
    end
    return rows
end

function fit_esns(train, val, center, spread)
    xtrain, xval = observations(train, center, spread), observations(val, center, spread)
    current_train, current_val = xtrain[:, :, end], xval[:, :, end]
    targets = [(row.future[1] - center) / spread for row in train]
    base = Dict(seed => initial_weights(seed) for seed in SEEDS)
    models = NamedTuple[]
    grids = Dict()
    for (name, activation) in ACTIVATIONS
        scores = NamedTuple[]
        best = nothing
        for rho in RADII, leak in LEAKS, gain in GAINS
            setup = (; rho, leak, gain)
            candidates = Dict(penalty => NamedTuple[] for penalty in RIDGES)
            cell = cell_for(activation, 4, 128, leak)
            for seed in SEEDS
                input, weights = base[seed]
                params = (; input_matrix=gain * input, reservoir_matrix=rho * weights)
                train_state = warm(cell, params, xtrain)
                train_features = features(current_train, train_state)
                val_state = warm(cell, params, xval)
                for penalty in RIDGES
                    readout = ridge(train_features, targets, penalty)
                    predicted = esn_rollout(cell, params, val_state, current_val,
                        readout, val, center, spread)
                    metrics = score(predicted, val).summary
                    push!(candidates[penalty], (; name, seed, setup, penalty, params, readout, metrics))
                end
            end
            for penalty in RIDGES
                fits = candidates[penalty]
                validation = mean_scores([model.metrics for model in fits])
                entry = (; setup, penalty, validation)
                push!(scores, entry)
                if best === nothing || rank_score(validation) < rank_score(best.entry.validation)
                    best = (; entry, fits)
                end
            end
        end
        grids[name] = scores
        append!(models, best.fits)
        println(name, " selected ", best.entry.setup, " ridge=", best.entry.penalty,
            " validation switch error=", best.entry.validation.balanced_error)
        flush(stdout)
    end
    return models, grids
end

function standardization(path)
    all_positions = reduce(vcat, (Float64.(row.position) for row in read_json(path)))
    return mean(all_positions), std(all_positions)
end

function fit(run)
    run_amplitude(run) == 0.30 || error("Fit only on the primary amplitude")
    lock_path = joinpath(run, "lock.json")
    isfile(lock_path) && error("Run already locked")
    source = source_hashes()
    reference_path = joinpath(run, "reference.json")
    reference = read_json(reference_path)
    reference.passed && Dict(String(k) => v for (k, v) in reference.source) == source ||
        error("Run the reference gate against the current sources")
    train = verified_windows(run, "train")
    val = verified_windows(run, "validation")
    train_path, _ = checked_file(run, "train")
    center, spread = standardization(train_path)
    esns, grids = fit_esns(train, val, center, spread)
    controls = fit_controls(train, val, center, spread)
    names = ["tanh", "sigmoid_direct", "sigmoid_koopman"]
    validation = Dict(name => mean_scores([m.metrics for m in vcat(esns, controls) if m.name == name])
        for name in vcat(["qt"], names))
    conventional = first(sort(names; by=name -> rank_score(validation[name])))
    model_path = joinpath(run, "models.jls")
    serialize(model_path * ".tmp", (; esns, controls, center, spread))
    mv(model_path * ".tmp", model_path; force=true)
    settings = [filter(pair -> first(pair) ∉ (:params, :readout, :basis, :dynamics),
        Dict(pairs(model))) for model in vcat(esns, controls)]
    source == source_hashes() || error("Source changed while fitting")
    write_json(lock_path, (; source, models_sha256=digest(model_path),
        dataset_sha256=digest(joinpath(run, "dataset.json")),
        verification_sha256=digest(joinpath(run, "verification.json")),
        reference_sha256=digest(reference_path), conventional, validation, settings, grids))
    println("Locked model settings. Best conventional validation model: ", conventional)
end

function assert_locked_file(run, filename, sha)
    path = joinpath(run, filename)
    digest(path) == sha || error("Locked artifact changed: $filename")
    return path
end

function locked_score(run, training_run)
    output_path = joinpath(run, "results.json")
    isfile(output_path) && error("Results already exist")
    amplitude = run_amplitude(run)
    lock_path = joinpath(training_run, "lock.json")
    lock = read_json(lock_path)
    Dict(String(k) => v for (k, v) in lock.source) == source_hashes() || error("Source changed after lock")
    assert_locked_file(training_run, "dataset.json", lock.dataset_sha256)
    assert_locked_file(training_run, "verification.json", lock.verification_sha256)
    assert_locked_file(training_run, "reference.json", lock.reference_sha256)
    model_path = assert_locked_file(training_run, "models.jls", lock.models_sha256)
    if amplitude == 0.35
        primary = read_json(joinpath(training_run, "results.json"))
        primary.decision == "advance" && primary.lock_sha256 == digest(lock_path) ||
            error("Amplitude transfer requires an advance result from the same lock")
    else
        run == training_run || error("Score the primary test from its locked directory")
    end
    rows = verified_windows(run, "test")
    models = deserialize(model_path)
    predictions, individual = NamedTuple[], NamedTuple[]
    scores = Dict{String,Vector{NamedTuple}}()
    function record(name, seed, matrix)
        result = score(matrix, rows)
        push!(get!(Vector{NamedTuple}, scores, name), result)
        push!(individual, (; name, seed, metrics=result.summary))
        push!(predictions, (; name, seed,
            position=matrix_rows(map(x -> isfinite(x) ? x : missing, matrix)), invalid=result.invalid))
    end
    x = observations(rows, models.center, models.spread)
    for model in models.esns
        activation = model.name == "qt" ? qt_activation : tanh
        cell = cell_for(activation, 4, 128, model.setup.leak)
        state = warm(cell, model.params, x)
        predicted = esn_rollout(cell, model.params, state, x[:, :, end], model.readout,
            rows, models.center, models.spread)
        record(model.name, model.seed, predicted)
    end
    for model in models.controls
        record(model.name, model.seed, control_prediction(model, rows, models.center, models.spread))
    end
    record("persistence", nothing, repeat([row.history[end] for row in rows], 1, HORIZON))
    physics_path, _ = checked_file(run, "test"; physics=true)
    physics = read_json(physics_path)
    record("physics", nothing, permutedims(reduce(hcat, physics)))
    averages = Dict(name => mean_scores([r.summary for r in result]) for (name, result) in scores)
    paired = paired_bootstrap(scores["tanh"], scores["qt"], rows)
    meets_baseline = averages["qt"].balanced_error <= averages[lock.conventional].balanced_error
    decision = if amplitude == 0.35
        "transfer"
    elseif paired.gain_pp >= 5 && paired.ci95_pp[1] > 0 && meets_baseline
        "advance"
    elseif paired.ci95_pp[2] < 5
        "close"
    else
        "inconclusive"
    end
    prediction_path = joinpath(run, "predictions.json")
    write_json(prediction_path, (; windows=rows, predictions))
    write_json(output_path, (; amplitude, decision, paired, means=averages, individual,
        conventional=lock.conventional, meets_baseline, coverage=coverage(rows),
        lock_sha256=digest(lock_path), dataset_sha256=digest(joinpath(run, "dataset.json")),
        verification_sha256=digest(joinpath(run, "verification.json")),
        predictions_sha256=digest(prediction_path)))
    println(decision, " ", paired, " best conventional=", lock.conventional)
    for name in sort!(collect(keys(averages)))
        println(name, " balanced_error=", averages[name].balanced_error, " RMSE=", averages[name].rmse)
    end
end

function archived_check(run)
    archive = read_json(ARCHIVE)
    by_split = Dict(split => filter(row -> row.split == split, archive.trajectories) for split in SPLITS)
    data = Dict(split => windows(by_split[split], split) for split in SPLITS)
    historical = read_json(joinpath(dirname(ARCHIVE), "results.json"))
    positions = reduce(vcat, (Float64.(row.position) for row in by_split["train"]))
    center, spread = mean(positions), std(positions)
    models = fit_controls(data["train"], data["validation"], center, spread;
        optimize_rollout=false, diagnostics=true)
    findings = NamedTuple[]
    for model in models
        method = model.name == "sigmoid_direct" ? "Direct" : "One-step Koopman"
        expected = only(filter(row -> row.activation == "Sigmoid" &&
            row.seed == model.seed && row.method == method, historical.runs))
        result = score(control_prediction(model, data["test"], center, spread), data["test"]).summary
        isapprox(result.balanced_error, expected.test.error; atol=1e-10, rtol=0) &&
            isapprox(result.rmse, expected.test.rmse; atol=1e-7, rtol=0) &&
            model.penalty == expected.regularization || error("Archive regression failed: $method seed $(model.seed)")
        push!(findings, (; method, model.seed, model.penalty, result))
    end
    write_json(joinpath(run, "archive-check.json"), (; passed=true, findings,
        dataset_sha256=digest(ARCHIVE), results_sha256=digest(joinpath(dirname(ARCHIVE), "results.json"))))
    println("Archived direct and one-step Koopman metrics matched for all three seeds.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (2, 3) || error("Usage: benchmark.jl reference|archive-check|fit|score RUN [TRAINING_RUN]")
    command, run = ARGS[1], abspath(ARGS[2])
    length(ARGS) == 3 && command != "score" && error("Only score accepts TRAINING_RUN")
    mkpath(run)
    if command == "reference"
        reference_check(run)
    elseif command == "archive-check"
        archived_check(run)
    elseif command == "fit"
        fit(run)
    elseif command == "score"
        locked_score(run, length(ARGS) == 3 ? abspath(ARGS[3]) : run)
    else
        error("Unknown command: $command")
    end
end


