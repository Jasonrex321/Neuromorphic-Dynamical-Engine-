
using JSON3, Random, SHA, Statistics

const PERIOD = 5π / 3
const BASE_STEP = PERIOD / 256
const STRIDE = 16
const HISTORY = 16
const HORIZON = 16
const THRESHOLD = 0.4
const SPLITS = ("train", "validation", "test")
const SEEDS = (7, 19, 43, 97, 113)
const RIDGES = (1e-6, 1e-4, 1e-2)
const SOLVER_PROJECT = normpath(joinpath(@__DIR__, "..", "..", "..",
    "DuffingNumIntegrate", "engine", "DuffingReference"))
const ARCHIVE = joinpath(@__DIR__, "..", "activation_rollout", "fresh_trajectories.json")

function write_json(path, value)
    temp = path * ".tmp"
    open(temp, "w") do io
        JSON3.write(io, value)
        println(io)
    end
    mv(temp, path; force=true)
end

read_json(path) = JSON3.read(read(path, String))
digest(path) = open(io -> bytes2hex(sha256(io)), path)
origins(split) = 256:(split == "train" ? STRIDE : 256):1280
switches(values, start) = any(value -> value * sign(start) <= -THRESHOLD, values)

function windows(trajectories, split; eligible_only = split != "train")
    rows = NamedTuple[]
    for row in trajectories
        for origin in origins(split)
            position = row.position[origin + 1]
            eligible_only && abs(position) < THRESHOLD && continue
            history = Float64.(row.position[(origin - STRIDE * (HISTORY - 1) + 1):STRIDE:(origin + 1)])
            future = Float64.(row.position[(origin + STRIDE + 1):STRIDE:(origin + STRIDE * HORIZON + 1)])
            phase = row.initial[3] + (2π / 256) * origin
            push!(rows, (; id=String(row.id), origin, history, future, phase,
                event=switches(future, position)))
        end
    end
    return rows
end

function coverage(rows)
    return (;
        switch_trajectories=length(Set(row.id for row in rows if row.event)),
        stay_trajectories=length(Set(row.id for row in rows if !row.event)),
        left_to_right=count(row -> row.event && row.history[end] < 0, rows),
        right_to_left=count(row -> row.event && row.history[end] > 0, rows),
        windows=length(rows))
end

sufficient(c) = c.switch_trajectories >= 40 && c.stay_trajectories >= 40 &&
    min(c.left_to_right, c.right_to_left) >= 10

function run_amplitude(run)
    amplitude = Float64(read_json(joinpath(run, "dataset.json")).amplitude)
    amplitude in (0.30, 0.35) || error("Unsupported benchmark amplitude")
    return amplitude
end

function source_hashes()
    paths = sort(filter(p -> endswith(p, ".jl") || endswith(p, ".wl") ||
        endswith(p, ".toml") || endswith(p, ".ps1"), readdir(@__DIR__)))
    return Dict(vcat([path => digest(joinpath(@__DIR__, path)) for path in paths],
        ["solver/" * path => digest(joinpath(SOLVER_PROJECT, path))
            for path in vcat(["Project.toml", "Manifest.toml"],
                joinpath.("src", sort(readdir(joinpath(SOLVER_PROJECT, "src")))))],
        ["phase1/feature_fixture" => digest(ARCHIVE),
            "reference/capture.py" => digest(joinpath(@__DIR__, "reference", "capture.py"))]))
end

function require_runtime()
    VERSION == v"1.12.6" || error("Use Julia 1.12.6")
    Threads.nthreads() == 1 || error("Use --threads=1")
    Base.JLOptions().fast_math == 2 || error("Use --math-mode=ieee")
end
