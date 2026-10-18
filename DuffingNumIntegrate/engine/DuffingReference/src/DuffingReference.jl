module DuffingReference

using TOML, Random, SHA, Statistics, Dates, Printf, LinearAlgebra
import Distributed, Serialization, JSON3, HDF5, DataInterpolations, DSP, BenchmarkTools, Tar, UUIDs
using SciMLBase: ODEProblem, solve, successful_retcode
using OrdinaryDiffEqHighOrderRK: DP8
using IRKGaussLegendre: IRKGL16
using OrdinaryDiffEqVerner: Vern9

"""Nondimensional Duffing parameters under x'' = -δv + αx - βx³ + A cos(ωt+φ₀)."""
struct DuffingParameters{T<:AbstractFloat}
    alpha::T
    beta::T
    delta::T
    amplitude::T
    omega::T
    phase::T
end

"""Write both derivatives into `du`; never mutate or retain the solver-owned `u`."""
function duffing!(du, u, p::DuffingParameters, t)
    x, v = u
    du[1] = v
    du[2] = -p.delta * v + p.alpha * x - p.beta * x^3 +
            p.amplitude * cos(p.omega * t + p.phase)
    return nothing
end

include("types.jl")
include("config.jl")
include("solvers.jl")
include("analytic.jl")
include("workers.jl")
include("reference.jl")
include("validation.jl")
include("sampling.jl")
include("qualification.jl")
include("benchmarks.jl")
include("storage.jl")
include("checkpoints.jl")
include("pipeline.jl")

export DuffingParameters, duffing!, DuffingCase, SolverConfig, ValidationConfig,
    TrajectoryResult, ReferenceBundle, ValidationReport, SamplingReport,
    BenchmarkReport, ExportManifest, PipelineConfig, EvidenceStatus, PASS, FAIL,
    UNVERIFIED, load_config, pilot_cases, solver_config, validation_config,
    validate_case, split_assignments, simulate, analytic_case, analytic_truth,
    build_reference, validate, qualify, benchmark_suite, export_dataset,
    run_pipeline, main

end
