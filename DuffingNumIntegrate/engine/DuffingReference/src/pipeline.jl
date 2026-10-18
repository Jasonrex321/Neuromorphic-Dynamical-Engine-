function baseline_identity(config)
    values = config.values
    contract = Dict{String,Any}(section => values[section] for section in ("pilot", "solver", "validation", "windows"))
    contract["equation"] = "dx=v;dv=-delta*v+alpha*x-beta*x^3+A*cos(omega*t+phase0);nondimensional;t0=0"
    io = IOBuffer()
    TOML.print(io, contract; sorted=true)
    project = dirname(Base.active_project())
    return Dict("contract_sha256" => bytes2hex(SHA.sha256(take!(io))),
        "project_sha256" => bytes2hex(SHA.sha256(read(joinpath(project, "Project.toml")))),
        "manifest_sha256" => bytes2hex(SHA.sha256(read(joinpath(project, "Manifest.toml")))),
        "production_bits" => 53, "math_mode" => "ieee", "threads" => 1,
        "julia_version" => string(VERSION))
end

function check_baseline(config; path=joinpath(dirname(Base.active_project()), "artifacts", "BASELINE.json"))
    if isfile(path)
        recorded = JSON3.read(read(path, String), Dict{String,Any})
        recorded["identity"] == baseline_identity(config) || throw(ArgumentError(
            "Established scientific/arithmetic/dependency baseline differs. Explicit approval and revalidation are required; no automatic baseline rewrite is permitted."))
    end
    return path
end

function logged_command(command, log_path)
    process = open(log_path, "w") do io
        process = run(pipeline(command; stdout=io, stderr=io); wait=false)
        wait(process)
        process
    end
    return Dict("status" => success(process) ? "PASS" : "FAIL", "exitcode" => process.exitcode,
        "log" => basename(log_path), "log_sha256"=>file_sha256(log_path))
end

function unit_evidence(directory)
    project = dirname(Base.active_project())
    script = joinpath(project, "test", "runtests.jl")
    command = `$(Base.julia_cmd()) --startup-file=no --compiled-modules=existing --threads=1 --math-mode=ieee --check-bounds=yes --project=$project $script`
    return logged_command(command, joinpath(directory, "unit-tests.log"))
end

function repeat_check_local(first_result, second_result, report, config, reference=nothing, windows=nothing)
    compatible = first_result.status == PASS && second_result.status == PASS &&
        same_ivp(first_result.case, second_result.case) && first_result.times == second_result.times &&
        all(getfield(first_result.config, name) == getfield(second_result.config, name) for name in fieldnames(SolverConfig))
    n = report.valid_last
    maximum_ratio = BigFloat(0)
    if compatible && n > 0
        scale = parse(BigFloat, config.state_scale)
        for i in 1:n, j in 1:2
            first_value = BigFloat(first_result.states[j, i])
            truth = isnothing(reference) ? first_value : reference.levels[reference.selected].states[j,
                searchsortedfirst(reference.levels[reference.selected].times, BigFloat(first_result.times[i]))]
            ratio = abs(first_value - BigFloat(second_result.states[j, i])) / (scale * (1 + abs(truth)))
            maximum_ratio = max(maximum_ratio, ratio)
        end
    end
    prefix_identity = false
    if compatible && !isnothing(reference) && !isnothing(windows)
        repeated = validate_local(second_result, reference, config)
        prefix_identity = repeated.valid_last == report.valid_last &&
            window_origins(repeated.valid_last, windows["history"], windows["forecast"], windows["stride"]) ==
            window_origins(report.valid_last, windows["history"], windows["forecast"], windows["stride"])
    end
    passed = compatible && n > 0 && maximum_ratio <= parse(BigFloat, config.repeat_fraction) && prefix_identity
    return Dict("case_id" => first_result.case.id, "method" => string(first_result.config.method),
        "status" => passed ? "PASS" : "FAIL", "samples_compared" => n,
        "maximum_fraction_of_acceptance_scale" => n == 0 ? nothing : string(maximum_ratio),
        "prefix_and_window_identity" => prefix_identity,
        "bitwise_claim" => false)
end

function python_preflight(directory)
    python = get(ENV, "DUFFING_PYTHON", "python")
    code = "import json,sys,numpy,h5py; print(json.dumps(dict(executable=sys.executable,python=sys.version,numpy=numpy.__version__,h5py=h5py.__version__)))"
    evidence = logged_command(`$python -c $code`, joinpath(directory, "python-preflight.log"))
    if evidence["status"] == "PASS"
        evidence["runtime"] = JSON3.read(read(joinpath(directory, "python-preflight.log"), String), Dict{String,Any})
    end
    write_json(joinpath(directory, "python-preflight.json"), evidence)
    return evidence
end

function failure_manifest(directory, qualification, units, provenance, reason)
    details = Dict{String,Any}("software" => "FAIL", "numerical" => "UNVERIFIED",
        "dataset" => "UNVERIFIED", "qualification" => qualification, "unit_evidence" => units,
        "provenance" => provenance, "attempted_cases" => 0, "planned_cases" => 32,
        "reason" => reason, "diagnostic_only" => true)
    compliance = compliance_evidence(FAIL, UNVERIFIED, UNVERIFIED, (; provenance, benchmarks=nothing))
    write_json(joinpath(directory, "compliance.json"), compliance)
    details["compliance_sha256"] = bytes2hex(SHA.sha256(read(joinpath(directory, "compliance.json"))))
    write_json(joinpath(directory, "manifest.json"), details)
    write_json(joinpath(directory, "INCOMPLETE.json"), Dict("status" => "UNVERIFIED", "reason" => reason))
    return ExportManifest(directory, FAIL, UNVERIFIED, UNVERIFIED, details)
end

function plot_data_local(results, references, config)
    curves = Dict{String,Any}[]
    for result in results
        reference = references[result.case.id]
        finest = reference.levels[reference.selected]
        n = length(result.times)
        errors = fill(NaN, 2, n)
        scale = parse(BigFloat, config.state_scale)
        for i in 1:n
            k = searchsortedfirst(finest.times, BigFloat(result.times[i]))
            k <= reference.valid_last && finest.times[k] == result.times[i] || continue
            for j in 1:2
                errors[j, i] = Float64(abs(BigFloat(result.states[j, i]) - finest.states[j, k]) /
                    (scale * (1 + abs(finest.states[j, k]))))
            end
        end
        push!(curves, Dict("case_id" => result.case.id, "method" => string(result.config.method),
            "time" => result.times, "scaled_errors" => errors,
            "conversion" => "Errors computed in BigFloat512, explicitly converted to Float64 for visualization only"))
    end
    return curves
end

function make_figures(directory, results, reports, sampling, benchmarks, references, config, pool)
    input = joinpath(directory, "plot-input.bin")
    curves = remote_job(pool, 512, :plot_data, results, references, validation_config(config))
    Serialization.serialize(input, (results, reports, sampling, benchmarks, curves))
    project = dirname(Base.active_project())
    script = joinpath(project, "scripts", "plot.jl")
    command = `$(Base.julia_cmd()) --startup-file=no --compiled-modules=existing --threads=1 --math-mode=ieee --project=$project $script $directory`
    evidence = logged_command(command, joinpath(directory, "figures.log"))
    if evidence["status"] == "PASS"
        evidence["files"] = JSON3.read(read(joinpath(directory, "figures.json"), String))
    end
    return evidence
end

function run_pipeline(config::PipelineConfig; output=nothing, case_ids=nothing, include_benchmarks=true,
        reference_cache=nothing, resume=nothing)
    require_ieee()
    LinearAlgebra.BLAS.set_num_threads(1)
    baseline_path = check_baseline(config)
    project = dirname(Base.active_project())
    parent = isnothing(output) ? joinpath(project, config.values["release"]["output"]) : abspath(output)
    mkpath(parent)
    directory = joinpath(parent, "run-" * Dates.format(Dates.now(Dates.UTC), "yyyymmddTHHMMSS") * "-" * string(UUIDs.uuid4())[1:8])
    mkdir(directory)
    println("Run directory: ", directory)
    try
    provenance = provenance_snapshot(config, directory)
    preflight = python_preflight(directory)
    preflight["status"] == "PASS" || return failure_manifest(directory, Dict("status"=>"UNVERIFIED"),
        preflight, provenance, "Python/NumPy/h5py preflight failed before numerical work")
    provenance["python_runtime"] = preflight["runtime"]
    identity = Dict("source"=>provenance["source_fingerprint"], "configuration"=>config.digest, "julia"=>string(VERSION))
    if !isnothing(resume)
        previous = JSON3.read(read(joinpath(resume, "provenance.json"), String), Dict{String,Any})
        previous["source_fingerprint"] == identity["source"] &&
            file_sha256(joinpath(resume, "configuration.toml")) == config.digest || error("Resume source/configuration differs; reuse the numerical reference cache in a new run instead")
        provenance["resumed_cases_from"] = abspath(resume)
        isnothing(reference_cache) && (reference_cache = previous["reference_cache"])
    end
    reference_cache = isnothing(reference_cache) ? joinpath(directory, "references") : abspath(reference_cache)
    provenance["reference_cache"] = reference_cache
    write_json(joinpath(directory, "provenance.json"), provenance)
    println("Running software contract tests")
    units = unit_evidence(directory)
    write_json(joinpath(directory, "unit-evidence.json"), units)
    units["status"] == "PASS" || return failure_manifest(directory, Dict("status" => "UNVERIFIED"), units, provenance, "Unit/export tests failed; numerical jobs were not started")
    return with_workers() do pool
        qualification = qualify(config; pool)
        write_json(joinpath(directory, "qualification.json"), qualification)
        qualification["status"] == "PASS" || return failure_manifest(directory, qualification, units, provenance,
            "Critical solver/physical qualification failed; candidate data generation was stopped")
        cases = pilot_cases(config)
        if !isnothing(case_ids)
            all(id in [c.id for c in cases] for id in case_ids) || throw(ArgumentError("Unknown requested case"))
            cases = filter(c -> c.id in case_ids, cases)
        end
        results = TrajectoryResult{Float64}[]
        reports = ValidationReport[]
        references = isfile(joinpath(reference_cache, "references.json")) ?
            load_reference_store(reference_cache; cases, config) : new_reference_store(reference_cache)
        sampling = Dict{String,Vector{SamplingReport}}()
        crosschecks, sensitivity, repeats = Dict{String,Any}[], Dict{String,Any}[], Dict{String,Any}[]
        selected = Set(c.id for c in representative_cases(pilot_cases(config)))
        vconfig = validation_config(config)
        cache = joinpath(directory, "case-records")
        mkpath(cache)
        for (index, c) in enumerate(cases)
            cached_path = isnothing(resume) ? "" : joinpath(resume, "case-records", c.id * ".bin")
            if !isempty(cached_path) && isfile(cached_path) && isfile(cached_path * ".json")
                saved = load_stage_checkpoint(cached_path, identity)
                saved.case_id == c.id && haskey(references, c.id) &&
                    saved.reference_key == references.entries[c.id].key || error("Resumed case/reference identity differs")
                append!(results, saved.results); append!(reports, saved.reports)
                append!(crosschecks, saved.crosschecks); append!(sensitivity, saved.sensitivity); append!(repeats, saved.repeats)
                sampling[c.id] = saved.sampling
                save_stage_checkpoint(joinpath(cache, c.id * ".bin"), saved, identity)
                println("Case ", index, "/", length(cases), " ", c.id, ": reused exact-source validated stage"); flush(stdout)
                continue
            end
            println("Case ", index, "/", length(cases), " ", c.id, haskey(references,c.id) ? ": cached references; current acceptance checks" : ": new production and refined references"); flush(stdout)
            if haskey(references, c.id)
                cached_reference = references[c.id]
                validate_reference_record(cached_reference, c, config)
                pairs = cached_reference.selected == 3 ? [(1,2),(2,3)] : [(3,4),(4,5)]
                reference = remote_job(pool, 512, :assemble_reference, c.id, cached_reference.levels,
                    cached_reference.selected, pairs, vconfig)
            else
                reference = build_reference(c, config; pool)
                try
                    save_reference!(references, c, config, reference)
                catch
                    Serialization.serialize(joinpath(directory,c.id * "-unverified-reference.bin"),reference)
                    rethrow()
                end
            end
            local_reports = ValidationReport[]
            local_results = TrajectoryResult{Float64}[]
            for method in (:dp8, :irkgl16)
                s = solver_config(config, method)
                result = simulate(c, s)
                report = validate(result, reference, vconfig; pool)
                push!(results, result)
                push!(local_results, result)
                push!(reports, report)
                push!(local_reports, report)
                repeated = simulate(c, s)
                push!(repeats, remote_job(pool, 512, :repeat, result, repeated, report, vconfig, reference, config.values["windows"]))
            end
            origins = paired_origins(local_reports[1], local_reports[2], config.values["windows"])
            sampling[c.id] = sampling_windows(reference, origins, config.values["windows"], vconfig; pool)
            if c.id in selected
                for method in (:dp8, :irkgl16)
                    s = solver_config(config, method; bits=256, reltol="1e-24", abstol="1e-24")
                    candidate = remote_job(pool, 256, :simulate, c, s, dense_times(c))
                    push!(crosschecks, remote_job(pool, 512, :crosscheck, candidate, reference))
                end
                push!(sensitivity, remote_job(pool, 512, :sensitivity, c, reference, config))
            end
            save_stage_checkpoint(joinpath(cache, c.id * ".bin"),
                (case_id=c.id, reference_key=references.entries[c.id].key, results=local_results,
                    reports=local_reports, sampling=sampling[c.id],
                    crosschecks=filter(x -> x["case_id"] == c.id, crosschecks),
                    sensitivity=filter(x -> x["case_id"] == c.id, sensitivity),
                    repeats=filter(x -> x["case_id"] == c.id, repeats)), identity)
            progress = Dict("completed_cases" => index, "requested_cases" => length(cases),
                "last_case" => c.id, "valid_samples" => Dict(string(r.method) => r.valid_last for r in local_reports),
                "passing_windows" => count(s -> s.status == PASS, sampling[c.id]))
            write_json(joinpath(directory, "progress.json"), progress; replace_existing=true)
            println("  verified samples=", [r.valid_last for r in local_reports],
                "; paired sampling-qualified windows=", progress["passing_windows"])
        end
        benchmarks = include_benchmarks ? benchmark_suite(cases, config; references, pool) : nothing
        isnothing(benchmarks) || write_json(joinpath(directory, "benchmarks.json"), benchmarks)
        figures = make_figures(directory, results, reports, sampling, benchmarks, references, config, pool)
        # Numerical workers are no longer needed; release their heaps before I/O.
        close_workers!(pool)
        GC.gc()
        source_fingerprint(project).digest == provenance["source_fingerprint"] ||
            error("Source/environment changed during the run; qualification cannot be reused")
        context = (; directory, config, references, sampling, qualification, unit_evidence=units,
            crosschecks, sensitivity, repeats, provenance, benchmarks, figures)
        evidence_files = Dict{String,String}()
        for name in ("unit-tests.log","unit-evidence.json","qualification.json","benchmarks.json","figures.json","figures.log")
            path = joinpath(directory,name)
            isfile(path) && (evidence_files[name] = file_sha256(path))
        end
        if isdir(joinpath(directory,"figures"))
            for (root,_,names) in walkdir(joinpath(directory,"figures")), name in names
                path = joinpath(root,name)
                evidence_files[relpath(path,directory)] = file_sha256(path)
            end
        end
        save_stage_checkpoint(joinpath(directory, "validated-context.bin"),
            (results=results, reports=reports, context=context, evidence_files=evidence_files), identity)
        exported = export_dataset(results, reports, context)
        println("Gates: software=", exported.software, ", numerical=", exported.numerical, ", dataset=", exported.dataset)
        return exported
    end
    catch err
        evidence = Dict("status" => "FAIL", "exception_type" => string(typeof(err)),
            "reason" => sprint(showerror, err), "trace" => sprint(showerror, err, catch_backtrace()),
            "configuration_sha256" => config.digest, "diagnostic_only" => true)
        write_json(joinpath(directory, "ERROR.json"), evidence)
        isfile(joinpath(directory, "INCOMPLETE.json")) ||
            write_json(joinpath(directory, "INCOMPLETE.json"), evidence)
        rethrow()
    end
end

function main(arguments=ARGS)
    isempty(arguments) && throw(ArgumentError("Usage: duffing.jl test|qualify|import-cache|pilot|all|export [--config PATH] [--output PATH] [--cache PATH] [--from RUN] [--resume RUN] [--case ID]"))
    command = first(arguments)
    options = Dict{String,String}()
    i = 2
    while i <= length(arguments)
        arguments[i] in ("--config", "--output", "--case", "--cache", "--from", "--resume") && i < length(arguments) || throw(ArgumentError("Unknown/missing command option"))
        haskey(options, arguments[i]) && throw(ArgumentError("Duplicate command option"))
        options[arguments[i]] = arguments[i + 1]
        i += 2
    end
    config = load_config(get(options, "--config", joinpath(@__DIR__, "..", "config", "training-pilot.toml")))
    if command == "test"
        directory = mktempdir()
        evidence = unit_evidence(directory)
        println(read(joinpath(directory, "unit-tests.log"), String))
        return evidence["status"] == "PASS" ? 0 : 1
    elseif command == "qualify"
        result = qualify(config)
        directory = get(options, "--output", mktempdir())
        mkpath(directory)
        write_json(joinpath(directory, "qualification.json"), result)
        println("Qualification: ", result["status"], "; report: ", joinpath(directory, "qualification.json"))
        return result["status"] == "PASS" ? 0 : 1
    elseif command in ("pilot", "all")
        ids = haskey(options, "--case") ? split(options["--case"], ',') : nothing
        result = run_pipeline(config; output=get(options, "--output", nothing), case_ids=ids,
            include_benchmarks=command == "all", reference_cache=get(options, "--cache", nothing),
            resume=get(options, "--resume", nothing))
        return result.dataset == PASS ? 0 : 2
    elseif command == "import-cache"
        all(haskey(options,key) for key in ("--from","--cache")) || throw(ArgumentError("import-cache requires --from RUN and --cache DIRECTORY"))
        store = import_reference_cache(options["--from"], options["--cache"], config)
        println("Verified reference checkpoints: ", length(store))
        return 0
    elseif command == "export"
        haskey(options,"--from") || throw(ArgumentError("export requires --from RUN"))
        result = export_checkpoint(options["--from"]; output=get(options,"--output",nothing))
        return result.dataset == PASS ? 0 : 2
    end
    throw(ArgumentError("Unknown command $command"))
end
