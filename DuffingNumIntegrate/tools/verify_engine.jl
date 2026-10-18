# Packaging smoke check; not a replacement for full numerical release qualification.
using DuffingReference
import JSON3, Tar, Dates

function main()
    root=normpath(joinpath(@__DIR__,".."))
    engine=joinpath(root,"engine","DuffingReference")
    config=load_config(joinpath(engine,"config","training-pilot.toml"))
    DuffingReference.check_baseline(config)
    original=JSON3.read(read(joinpath(root,"data","accepted-pilot","provenance.json"),String),Dict{String,Any})
    unchanged=("src/DuffingReference.jl","src/types.jl","src/config.jl","src/solvers.jl",
        "src/analytic.jl","src/workers.jl","src/reference.jl","src/validation.jl","src/sampling.jl",
        "src/qualification.jl","src/benchmarks.jl","Project.toml","Manifest.toml")
    for relative in unchanged
        DuffingReference.file_sha256(joinpath(engine,relative))==original["project_files"][relative] || error("Numerical source changed: $relative")
    end
    parent=joinpath(root,"outputs","verification")
    mkpath(parent)
    directory=mktempdir(parent;prefix="engine-check-",cleanup=false)
    evidence=DuffingReference.provenance_snapshot(config,directory)
    extracted=joinpath(directory,"source-readback")
    Tar.extract(joinpath(directory,"source.tar"),extracted)
    for (relative,checksum) in evidence["project_files"]
        DuffingReference.file_sha256(joinpath(extracted,"DuffingReference",relative))==checksum || error("Standalone source archive omitted $relative")
    end
    rows=Dict{String,Any}[]
    for method in (:dp8,:irkgl16)
        case=analytic_case(:driven;duration=1.0,samples=65)
        result=simulate(case,solver_config(config,method))
        analytic_difference=DuffingReference.analytic_error(result)
        result.status==PASS && analytic_difference<=1e-12 || error("Driven analytic smoke check failed")
        push!(rows,Dict("method"=>string(method),"status"=>"PASS","maximum_normalized_analytic_error"=>analytic_difference))
    end
    report=Dict("status"=>"PASS","scope"=>"Unchanged numerical-source hashes, preserved baseline identity, standalone source archive round-trip, two short driven-analytic solves",
        "platform"=>Sys.MACHINE,"julia"=>string(VERSION),"source_files_checked"=>length(unchanged),
        "archive_files_checked"=>length(evidence["project_files"]),"rows"=>rows,
        "limitation"=>"This packaging smoke check does not certify a new full 32-case dataset.")
    DuffingReference.write_json(joinpath(directory,"packaging-check.json"),report)
    JSON3.pretty(stdout,report);println("\nEvidence directory: ",directory)
end
main()
