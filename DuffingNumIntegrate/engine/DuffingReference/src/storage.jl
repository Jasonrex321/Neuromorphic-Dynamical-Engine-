function jsonable(value)
    value isa EvidenceStatus && return status_name(value)
    value isa BigFloat && return Dict("decimal" => string(value), "precision_bits" => precision(value))
    value isa AbstractFloat && return isfinite(value) ? value : string(value)
    (isnothing(value) || value isa Union{AbstractString,Integer,Bool}) && return value
    value isa Symbol && return string(value)
    value isa AbstractDict && return Dict(string(k) => jsonable(v) for (k, v) in value)
    value isa Union{AbstractArray,Tuple} && return map(jsonable, collect(value))
    return Dict(string(k) => jsonable(getfield(value, k)) for k in fieldnames(typeof(value)))
end

function write_json(path, value; replace_existing=false)
    isfile(path) && !replace_existing && throw(ArgumentError("Refusing to overwrite $path"))
    mkpath(dirname(path))
    temporary = path * ".partial-" * string(UUIDs.uuid4())
    open(temporary, "w") do io
        JSON3.pretty(io, jsonable(value))
        println(io)
    end
    JSON3.read(read(temporary, String)) # Verify syntax before finalizing.
    mv(temporary, path; force=replace_existing)
    return path
end

function git_text(repository, arguments...)
    command = `git -C $repository $arguments`
    try
        return read(pipeline(command; stderr=devnull), String)
    catch err
        return "UNAVAILABLE: " * sprint(showerror, err)
    end
end

function source_fingerprint(project)
    hashes = Dict{String,String}()
    for relative in ("Project.toml", "Manifest.toml", "README.md", "requirements-readback.txt", "LocalPreferences.toml")
        path = joinpath(project, relative)
        isfile(path) && (hashes[relative] = bytes2hex(SHA.sha256(read(path))))
    end
    for directory in ("src", "scripts", "test", "config", "docs")
        root = joinpath(project, directory)
        isdir(root) || continue
        for (folder, directories, files) in walkdir(root)
            filter!(!=("__pycache__"), directories)
            for file in files
                any(endswith(file, extension) for extension in (".jl", ".py", ".ps1", ".toml", ".md", ".json", ".txt", ".yml", ".yaml")) || continue
                path = joinpath(folder, file)
                relative = replace(relpath(path, project), '\\' => '/')
                hashes[relative] = bytes2hex(SHA.sha256(read(path)))
            end
        end
    end
    canonical = join(["$path=$(hashes[path])" for path in sort!(collect(keys(hashes)))], "\n")
    return (digest=bytes2hex(SHA.sha256(canonical)), files=hashes)
end

function provenance_snapshot(config::PipelineConfig, directory)
    project = dirname(Base.active_project())
    repository = dirname(project)
    git_inventory = git_text(repository, "ls-files", "-co", "--exclude-standard", "-z")
    # Standalone distributions have no Git checkout. Archive the fingerprinted
    # engine sources instead of interpreting a diagnostic message as a path.
    files = startswith(git_inventory, "UNAVAILABLE:") ?
        [joinpath(basename(project), relative) for relative in keys(source_fingerprint(project).files)] :
        split(git_inventory, '\0'; keepempty=false)
    staging = mktempdir()
    inventory = Dict{String,String}()
    for relative in unique(files)
        path = normpath(joinpath(repository, relative))
        check = relpath(path, repository)
        (isabspath(check) || check == ".." || startswith(check, "../") || startswith(check, "..\\")) &&
            error("Source inventory escapes repository")
        isfile(path) && !islink(path) || continue
        destination = joinpath(staging, relative)
        mkpath(dirname(destination))
        cp(path, destination)
        inventory[replace(relative, '\\' => '/')] = bytes2hex(SHA.sha256(read(path)))
    end
    archive = joinpath(directory, "source.tar")
    isfile(archive) && error("Source archive already exists")
    Tar.create(staging, archive)
    cp(joinpath(project, "Project.toml"), joinpath(directory, "Project.toml"))
    cp(joinpath(project, "Manifest.toml"), joinpath(directory, "Manifest.toml"))
    cp(config.path, joinpath(directory, "configuration.toml"))
    diff = git_text(repository, "diff", "--binary", "HEAD")
    write(joinpath(directory, "working-tree.diff"), diff)
    fingerprint = source_fingerprint(project)
    return Dict{String,Any}("source_fingerprint" => fingerprint.digest,
        "source_files" => inventory, "project_files" => fingerprint.files,
        "revision" => strip(git_text(repository, "rev-parse", "HEAD")),
        "branch" => strip(git_text(repository, "branch", "--show-current")),
        "working_tree_status" => git_text(repository, "status", "--porcelain=v1"),
        "source_archive_sha256" => bytes2hex(SHA.sha256(read(archive))),
        "configuration_sha256" => config.digest, "julia_version" => string(VERSION),
        "platform" => Sys.MACHINE, "kernel" => string(Sys.KERNEL),
        "cpu" => Sys.CPU_NAME, "word_size" => Sys.WORD_SIZE,
        "threads" => Threads.nthreads(), "math_mode" => Int(Base.JLOptions().fast_math),
        "blas_configuration" => sprint(show, LinearAlgebra.BLAS.get_config()),
        "blas_threads" => LinearAlgebra.BLAS.get_num_threads(),
        "bigfloat_library" => string(Base.MPFR.version()),
        "timestamp_utc" => string(Dates.now(Dates.UTC)),
        "reproducibility" => "Numerical acceptance; bitwise reproducibility is not claimed")
end

function dataset_digest(values::AbstractVector{<:Union{Float64,Int64}})
    words = htol.(reinterpret(UInt64, values))
    # SHA's generic non-dense input path is slow under the required bounds checks.
    # Materialize identical bytes; keep the SHA-256 algorithm and schema unchanged.
    return bytes2hex(SHA.sha256(Vector{UInt8}(reinterpret(UInt8, words))))
end
dataset_digest(values::AbstractVector{String}) =
    bytes2hex(SHA.sha256(Vector{UInt8}(codeunits(String(JSON3.write(values))))))

"""Hash a file with bounded working memory using the maintained SHA stream API."""
file_sha256(path::AbstractString) = open(io -> bytes2hex(SHA.sha256(io, 1024^2)), path)

function precise_strings(values::AbstractVector{BigFloat}, bits::Int)
    all(precision(v) == bits for v in values) || error("Mixed/unexpected stored reference precision")
    strings = string.(values)
    all(BigFloat(strings[i]; precision=bits) == values[i] for i in eachindex(values)) ||
        error("BigFloat decimal representation did not round-trip")
    return strings
end

function put_dataset!(group, name, values::AbstractVector, expected)
    data = collect(values)
    group[name] = data
    path = rstrip(HDF5.name(group), '/') * "/" * name
    digest = dataset_digest(data)
    # Verify values immediately, then retain only a small descriptor for the
    # independent post-close readback. Do not hold millions of strings alive.
    expected[path] = (digest=digest, element_type=eltype(data), dimensions=size(data))
    dataset = group[name]
    try
        isequal(read(dataset), data) || error("Immediate HDF value mismatch at $path")
        HDF5.attributes(dataset)["sha256"] = digest
    finally
        close(dataset)
    end
    return nothing
end

function put_attributes!(group, attributes, expected_attributes)
    for (key, value) in attributes
        HDF5.attributes(group)[key] = value
        expected_attributes[(HDF5.name(group), key)] = value
    end
    return nothing
end

function write_checked_hdf(writer::Function, path)
    ispath(path) && throw(ArgumentError("Refusing to overwrite $path"))
    temporary = path * ".partial-" * string(UUIDs.uuid4())
    expected = Dict{String,Any}()
    attributes = Dict{Tuple{String,String},Any}()
    writing = @elapsed HDF5.h5open(temporary, "w") do file
        put_attributes!(file, Dict("schema_version" => 1, "units" => "nondimensional",
            "index_base" => 0), attributes)
        writer(file, expected, attributes)
    end
    verifying = @elapsed HDF5.h5open(temporary, "r") do file
        for (name, descriptor) in expected
            dataset = file[name]
            try
                actual = read(dataset)
                eltype(actual) == descriptor.element_type && size(actual) == descriptor.dimensions || error("HDF type/shape mismatch at $name")
                digest = dataset_digest(actual)
                digest == descriptor.digest && HDF5.read_attribute(dataset, "sha256") == digest || error("HDF checksum mismatch")
            finally
                close(dataset)
            end
        end
        for ((name, key), value) in attributes
            group = name == "/" ? file : file[name]
            try
                isequal(HDF5.read_attribute(group, key), value) || error("Attribute mismatch: $name/$key")
            finally
                group === file || close(group)
            end
        end
    end
    mv(temporary, path)
    hashing = @elapsed digest = file_sha256(path)
    return Dict("path" => basename(path), "sha256" => digest,
        "julia_roundtrip" => "PASS", "datasets_checked" => length(expected),
        "stage_seconds"=>Dict("write_and_immediate_verification"=>writing,
            "post_close_readback"=>verifying,"stream_file_hash"=>hashing),
        "verification_storage"=>"One dataset of values at a time; retained descriptors contain dimensions, types and SHA-256 only")
end

function write_case_data!(group, result::TrajectoryResult, expected, attributes; last_sample=length(result.times))
    c, p = result.case, result.case.parameters
    count = min(last_sample, length(result.times), size(result.states, 2))
    put_attributes!(group, Dict("case_id" => c.id, "preset" => c.preset,
        "family" => c.family, "solver" => string(result.config.method),
        "solver_status" => status_name(result.status), "precision_bits" => result.config.precision_bits,
        "nominal_dt" => Float64(c.nominal_dt), "phase_convention" => "theta=omega*t+phase0; t0=0",
        "intended_json" => String(JSON3.write(c.intended)),
        "statistics_json" => String(JSON3.write(jsonable(result.statistics))),
        "reasons_json" => String(JSON3.write(result.reasons)),
        "solver_config_json" => String(JSON3.write(jsonable(result.config)))), attributes)
    for (name, values) in (("time", result.times[1:count]),
            ("position", result.states[1, 1:count]), ("velocity", result.states[2, 1:count]))
        data = eltype(values) == BigFloat ? precise_strings(values, result.config.precision_bits) : values
        put_dataset!(group, name, data, expected)
    end
    parameters = [p.alpha, p.beta, p.delta, p.amplitude, p.omega, p.phase, c.initial...]
    put_dataset!(group, "parameter_names", ["alpha", "beta", "delta", "amplitude", "omega", "phase0", "x0", "v0"], expected)
    data = eltype(parameters) == BigFloat ? precise_strings(parameters, result.config.precision_bits) : parameters
    put_dataset!(group, "parameters", data, expected)
    if eltype(result.times) == Float64
        phases = p.omega .* result.times[1:count] .+ p.phase
        put_dataset!(group, "forcing_cos", cos.(phases), expected)
        put_dataset!(group, "forcing_sin", sin.(phases), expected)
    end
    return nothing
end

function write_raw(path, results, reports, references)
    report_map = Dict((r.case_id, r.method) => r for r in reports)
    return write_checked_hdf(path) do file, expected, attributes
        put_attributes!(file, Dict("kind" => "raw_diagnostics_and_qualified_prefixes"), attributes)
        root = HDF5.create_group(file, "trajectories")
        for id in sort!(unique([r.case.id for r in results]))
            case_group = HDF5.create_group(root, id)
            for result in filter(r -> r.case.id == id, results)
                group = HDF5.create_group(case_group, string(result.config.method))
                report = report_map[(id, result.config.method)]
                put_attributes!(group, Dict("validated_last_zero_based" => report.valid_last - 1,
                    "validation_status" => status_name(report.status),
                    "tail_is_unverified" => report.valid_last < length(result.times)), attributes)
                write_case_data!(group, result, expected, attributes)
            end
        end
        refroot = HDF5.create_group(file, "references")
        for id in sort!(collect(keys(references)))
            reference = references[id]
            group = HDF5.create_group(refroot, id)
            put_attributes!(group, Dict("selected_level" => reference.selected,
                "validated_last_zero_based" => reference.valid_last - 1,
                "disagreement_precision_bits" => 512,
                "refinement_pairs_json" => String(JSON3.write(reference.selected == 3 ? [[1, 2], [2, 3]] : [[3, 4], [4, 5]])),
                "reasons_json" => String(JSON3.write(reference.reasons)),
                "reference_status" => status_name(reference.status)), attributes)
            for (j, component) in enumerate(("position", "velocity"))
                put_dataset!(group, "disagreement_" * component,
                    precise_strings(reference.disagreement[j, :], 512), expected)
            end
            for (i, level) in enumerate(reference.levels)
                child = HDF5.create_group(group, "level_$i")
                write_case_data!(child, level, expected, attributes)
            end
        end
    end
end

function write_training(path, preset, method, results, reports, sampling, assignments, windows)
    lookup = Dict((r.case_id, r.method) => r for r in reports)
    accepted = Dict{String,Vector{Int}}()
    for result in filter(r -> r.case.preset == preset && r.config.method == method, results)
        id = result.case.id
        accepted[id] = [Int(s.metrics["origin_zero_based"]) for s in get(sampling, id, SamplingReport[]) if s.status == PASS]
    end
    summary = write_checked_hdf(path) do file, expected, attributes
        put_attributes!(file, Dict("kind" => "paired_training_windows", "preset" => preset,
            "solver" => string(method), "history" => windows["history"],
            "forecast" => windows["forecast"], "stride" => windows["stride"],
            "normalization" => "none; fit downstream on training cases only"), attributes)
        root = HDF5.create_group(file, "trajectories")
        ids, splits, origins = String[], String[], Int64[]
        for result in filter(r -> r.case.preset == preset && r.config.method == method, results)
            id = result.case.id
            group = HDF5.create_group(root, id)
            last_sample = min(lookup[(id, :dp8)].valid_last, lookup[(id, :irkgl16)].valid_last)
            write_case_data!(group, result, expected, attributes; last_sample)
            put_attributes!(group, Dict("split" => assignments[id], "paired_prefix_samples" => last_sample), attributes)
            for origin in accepted[id]
                push!(ids, id)
                push!(splits, assignments[id])
                push!(origins, origin)
            end
        end
        table = HDF5.create_group(file, "windows")
        put_dataset!(table, "case_id", ids, expected)
        put_dataset!(table, "split", splits, expected)
        put_dataset!(table, "origin", origins, expected)
    end
    summary["windows_by_case"] = Dict(id => length(origins) for (id, origins) in accepted)
    return summary
end

function python_verify(path; log_path=path * ".python.log")
    script = joinpath(@__DIR__, "..", "scripts", "read_dataset.py")
    python = get(ENV, "DUFFING_PYTHON", "python")
    command = `$python $script --verify $path`
    process = open(log_path, "w") do io
        run(pipeline(command; stdout=io, stderr=io); wait=false)
    end
    wait(process)
    return Dict("status" => success(process) ? "PASS" : "FAIL", "log" => basename(log_path),
        "exitcode" => process.exitcode)
end

function export_dataset(results, reports, context)
    export_started = time()
    directory, config = context.directory, context.config
    cases = pilot_cases(config)
    assignments = split_assignments(cases; seed=config.values["windows"]["split_seed"])
    files = Dict{String,Any}[]
    push!(files, write_raw(joinpath(directory, "raw.h5"), results, reports, context.references))
    for preset in sort!(unique(c.preset for c in cases)), method in (:dp8, :irkgl16)
        push!(files, write_training(joinpath(directory, "training_$(preset)_$(method).h5"),
            preset, method, results, reports, context.sampling, assignments, config.values["windows"]))
    end
    for file in files
        elapsed = @elapsed file["python_readback"] = python_verify(joinpath(directory, file["path"]))
        file["stage_seconds"]["python_readback"] = elapsed
    end
    export_seconds = time() - export_started
    coverage = Dict(c.id => count(r -> r.status == PASS, get(context.sampling, c.id, SamplingReport[])) for c in cases)
    software = context.qualification["status"] == "PASS" && context.unit_evidence["status"] == "PASS" &&
        all(f["python_readback"]["status"] == "PASS" for f in files) ? PASS : FAIL
    numerical = software == PASS && length(context.crosschecks) == 8 &&
        all(check["status"] == "PASS" for check in context.crosschecks) &&
        length(context.repeats) == 64 && all(check["status"] == "PASS" &&
            get(check,"prefix_and_window_identity",false) for check in context.repeats) &&
        all(r.status == PASS for r in results) ? PASS : FAIL
    enough = length(cases) == config.values["release"]["minimum_cases"] &&
        all(n >= config.values["release"]["minimum_windows_per_case"] for n in values(coverage))
    attempted = Set(result.case.id for result in results)
    complete = attempted == Set(c.id for c in cases) && length(results) == 2length(cases)
    benchmark_complete = !isnothing(context.benchmarks) && context.benchmarks.status == PASS
    dataset = numerical == PASS && enough && complete && benchmark_complete && context.figures["status"] == "PASS" ? PASS : FAIL
    details = Dict{String,Any}("schema_version" => 1, "files" => files,
        "coverage" => coverage, "attempted_cases" => length(attempted),
        "planned_cases" => length(cases), "split_assignments" => assignments,
        "software" => status_name(software), "numerical" => status_name(numerical),
        "dataset" => status_name(dataset), "qualification" => context.qualification,
        "storage_seconds_through_all_readbacks"=>export_seconds,
        "storage_policy"=>"Schema-v1 HDF5; dense-byte SHA-256 and bounded verification; compression remains experimental",
        "unit_evidence" => context.unit_evidence, "crosschecks" => context.crosschecks,
        "repeat_checks" => context.repeats, "sensitivity" => context.sensitivity,
        "validation" => reports, "sampling" => context.sampling,
        "provenance" => context.provenance,
        "benchmarks" => context.benchmarks, "figures" => context.figures,
        "claims" => ["Only listed windows are qualified for learning",
            "Unverified raw tails and failures are diagnostic material",
            "No long-time attractor representativeness, Koopman benefit, or rigorous error bound is claimed"])
    compliance = compliance_evidence(software, numerical, dataset, context)
    write_json(joinpath(directory, "compliance.json"), compliance)
    details["compliance_sha256"] = bytes2hex(SHA.sha256(read(joinpath(directory, "compliance.json"))))
    write_json(joinpath(directory, "manifest.json"), details)
    if dataset == PASS
        baseline_path = check_baseline(config)
        if !isfile(baseline_path)
            mkpath(dirname(baseline_path))
            write_json(baseline_path, Dict("identity" => baseline_identity(config), "accepted_run" => directory,
                "policy" => "Changes require explicit approval and revalidation"))
        end
        write_json(joinpath(directory, "ACCEPTED.json"), Dict("manifest_sha256" =>
            bytes2hex(SHA.sha256(read(joinpath(directory, "manifest.json")))), "status" => "PASS"))
    else
        write_json(joinpath(directory, "INCOMPLETE.json"), Dict("status" => "FAIL",
            "reason" => "Software, numerical qualification or all-case paired-window coverage did not pass"))
    end
    return ExportManifest(directory, software, numerical, dataset, details)
end

function compliance_evidence(software, numerical, dataset, context)
    path = joinpath(@__DIR__, "..", "docs", "COMPLIANCE.md")
    rows = Dict{String,Any}[]
    numerical_rules = Set(["2.1", "3.1", "4.1", "4.2", "4.3", "4.4", "4.5", "4.7"])
    storage_rules = Set(["7.1", "7.2", "7.3", "7.4", "7.5", "7.6"])
    for line in eachline(path)
        match_result = match(r"^\|\s*(\d+\.\d+)\s*\|\s*([CHS])\s*\|", line)
        isnothing(match_result) && continue
        parts = strip.(split(line, '|'))
        id, tier = match_result.captures
        status = tier == "H" || tier == "S" ? "REVIEWED" : "TESTED"
        software != PASS && (status = "UNVERIFIED")
        id in numerical_rules && numerical != PASS && (status = "BLOCKED")
        id in storage_rules && software != PASS && (status = "BLOCKED")
        id == "5.5" && (isnothing(context.benchmarks) || context.benchmarks.status != PASS) && (status = "UNVERIFIED")
        id == "8.1" && dataset != PASS && (status = "BLOCKED")
        push!(rows, Dict("rule" => id, "tier" => tier, "requirement" => parts[4],
            "evidence_map" => parts[5], "status" => status,
            "source_fingerprint" => context.provenance["source_fingerprint"]))
    end
    length(rows) == 46 || error("Compliance ledger does not cover all 46 rules")
    return Dict("rules" => rows, "rule_count" => 46,
        "semantics" => Dict("TESTED" => "Implementation evidence in tests/reports; not formal proof",
            "REVIEWED" => "Manual source/policy review with supporting tests where applicable",
            "BLOCKED" => "Relevant numerical/release criterion unmet; release withheld",
            "UNVERIFIED" => "Required evidence was not obtained"),
        "baseline_policy" => "No accepted baseline is automatically replaced")
end
