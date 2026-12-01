
include("common.jl")
using DuffingReference
require_runtime()

function solve_position(id, initial, amplitude, times)
    x, v, phase = initial
    p = DuffingParameters(1.0, 1.0, 0.2, amplitude, 1.2, phase)
    case = DuffingCase(id, "phase2", id, p, [x, v], times, times[2],
        Dict{String,String}(), :production)
    result = simulate(case, SolverConfig())
    result.status == PASS || error("Solve failed for $id: $(result.reasons)")
    return vec(result.states[1, :])
end

function generate(run, amplitude)
    isfile(joinpath(run, "dataset.json")) && error("Dataset exists. Use a fresh run directory.")
    mkpath(run)
    times = collect((0:1536) .* BASE_STEP)
    partitions = amplitude == 0.30 ? SPLITS : ("test",)
    counts = Dict("train"=>128, "validation"=>64, "test"=>128)
    seed_offset = amplitude == 0.30 ? 0 : 100
    seeds = Dict(name => 2026110700 + k + seed_offset for (k, name) in enumerate(SPLITS))
    manifest = Dict{String,Any}()
    initials = Set{NTuple{3,Float64}}()
    for split in partitions
        rng = Xoshiro(seeds[split])
        trajectories = NamedTuple[]
        function add!(count)
            for i in (length(trajectories) + 1):(length(trajectories) + count)
                initial = (3rand(rng) - 1.5, 2rand(rng) - 1, 2π * rand(rng))
                initial in initials && error("Repeated initial condition")
                push!(initials, initial)
                id = "$split-$i"
                push!(trajectories, (; id, initial, position=solve_position(id, initial, amplitude, times)))
            end
        end
        add!(counts[split])
        if split == "test"
            for _ in 1:2
                sufficient(coverage(windows(trajectories, split))) && break
                add!(64)
            end
        end
        rows = windows(trajectories, split; eligible_only=split != "train")
        counts[split] = length(trajectories)
        manifest[split] = (; seed=seeds[split], ids=[row.id for row in trajectories],
            coverage=coverage(windows(trajectories, split; eligible_only=true)))
        path = joinpath(run, "$split.json")
        write_json(path, trajectories)
        manifest[split] = merge(manifest[split], (; sha256=digest(path)))
        if split != "train"
            # Precompute this deterministic baseline from the public observation interface.
            forecast_times = collect((0:HORIZON) .* (STRIDE * BASE_STEP))
            physics = map(rows) do row
                x, previous, oldest = row.history[end], row.history[end-1], row.history[end-2]
                v = (3x - 4previous + oldest) / (2STRIDE * BASE_STEP)
                solve_position(row.id, (x, v, row.phase), amplitude, forecast_times)[2:end]
            end
            physics_path = joinpath(run, "$split-physics.json")
            write_json(physics_path, physics)
            manifest[split] = merge(manifest[split], (; physics_sha256=digest(physics_path)))
        end
        println(split, " ", manifest[split].coverage)
    end
    write_json(joinpath(run, "dataset.json"), (; amplitude, periods=6, samples_per_period=256,
        partitions=manifest, julia=string(VERSION),
        solver_manifest_sha256=digest(joinpath(SOLVER_PROJECT, "Manifest.toml")),
        generator_sha256=digest(@__FILE__)))
end

length(ARGS) == 2 || error("Usage: data.jl RUN 0.30|0.35")
amplitude = parse(Float64, ARGS[2])
amplitude in (0.30, 0.35) || error("Unsupported amplitude")
generate(abspath(ARGS[1]), amplitude)
