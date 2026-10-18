@enum EvidenceStatus PASS FAIL UNVERIFIED

"""An owned two-state initial-value problem. `intended` retains pre-conversion inputs."""
struct DuffingCase{T<:AbstractFloat}
    id::String
    preset::String
    family::String
    parameters::DuffingParameters{T}
    initial::Vector{T}
    times::Vector{T}
    nominal_dt::T
    intended::Dict{String,String}
    regime::Symbol
end

Base.@kwdef struct SolverConfig
    method::Symbol = :dp8
    precision_bits::Int = 53
    reltol::String = "1e-13"
    abstol::String = "1e-15"
    maxiters::Int = 10_000_000
    maxtrials::Int = 5
end

Base.@kwdef struct ValidationConfig
    state_scale::String = "1e-12"
    candidate_margin::String = "0.99"
    reference_scale::String = "1e-15"
    sampling_scale::String = "1e-6"
    spectral_fraction::String = "1e-6"
    spectral_change::String = "1e-7"
    variance_floor::String = "1e-24"
    repeat_fraction::String = "0.01"
end

struct TrajectoryResult{T<:AbstractFloat}
    case::DuffingCase{T}
    config::SolverConfig
    times::Vector{T}
    states::Matrix{T}
    status::EvidenceStatus
    reasons::Vector{String}
    statistics::Dict{String,Any}
end

struct ReferenceBundle
    case_id::String
    levels::Vector{TrajectoryResult{BigFloat}}
    selected::Int
    valid_last::Int  # Julia one-based inclusive; zero means no accepted sample.
    disagreement::Matrix{BigFloat}
    status::EvidenceStatus
    reasons::Vector{String}
end

struct ValidationReport
    case_id::String
    method::Symbol
    status::EvidenceStatus
    valid_last::Int
    metrics::Dict{String,Any}
    reasons::Vector{String}
end

struct SamplingReport
    case_id::String
    first::Int
    last::Int
    status::EvidenceStatus
    metrics::Dict{String,Any}
    reasons::Vector{String}
end

struct BenchmarkReport
    rows::Vector{Dict{String,Any}}
    status::EvidenceStatus
    reasons::Vector{String}
end

struct ExportManifest
    directory::String
    software::EvidenceStatus
    numerical::EvidenceStatus
    dataset::EvidenceStatus
    details::Dict{String,Any}
end

struct PipelineConfig
    path::String
    values::Dict{String,Any}
    digest::String
end

"""Keep exact bit identities in comparisons; do not reinterpret intended decimals here."""
function lift_case(c::DuffingCase, ::Type{T}, times=c.times) where {T<:AbstractFloat}
    p = c.parameters
    parameters = DuffingParameters(T(p.alpha), T(p.beta), T(p.delta),
        T(p.amplitude), T(p.omega), T(p.phase))
    return DuffingCase(c.id, c.preset, c.family, parameters, T.(c.initial),
        T.(times), T(c.nominal_dt), copy(c.intended), c.regime)
end

status_name(s::EvidenceStatus) = string(s)
