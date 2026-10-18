using Test, DuffingReference, Random, HDF5, DataInterpolations

const DR = DuffingReference

@testset "Duffing reference contract" begin
    @test Base.JLOptions().fast_math == 2
    @test Threads.nthreads() == 1
    @test isnan(Base.FastMath.sub_fast(Inf, Inf))
    config = load_config(joinpath(@__DIR__, "..", "config", "pilot.toml"))
    cases = pilot_cases(config)

    @testset "Physical contract and ownership" begin
        p = DuffingParameters(1.0, 1.0, 0.2, 0.3, 1.2, 0.7)
        u, du = [0.5, -0.25], fill(NaN, 2)
        before = copy(u)
        @test (@inferred duffing!(du, u, p, 0.4)) === nothing
        @test du[1] == -0.25
        @test du[2] ≈ 0.425 + 0.3cos(1.18)
        @test u == before
        first_result = copy(du)
        duffing!(du, u, p, 0.4)
        @test du == first_result
        @test isbitstype(typeof(p))
        @test DR.energy(1.0, 0.0, p) == -0.25
        @test DR.number(BigFloat, "0.1") != BigFloat(0.1)
        @test precision(BigFloat("0.1"; precision=384)) == 384
    end

    @testset "Pilot inputs and nonleaking splits" begin
        @test length(cases) == 32
        @test length(unique(c.id for c in cases)) == 32
        assignments = split_assignments(cases)
        @test assignments == split_assignments(cases)
        for preset in ("a1", "a2")
            split_counts = Dict(s => count(c -> c.preset == preset && assignments[c.id] == s, cases) for s in ("train", "validation", "test"))
            @test split_counts == Dict("train" => 12, "validation" => 2, "test" => 2)
        end
        for family in unique(c.family for c in cases)
            @test length(unique(assignments[c.id] for c in cases if c.family == family)) == 1
        end
        for c in cases
            @test length(c.times) == 2561
            @test first(c.times) == 0.0
            @test last(c.times) == 2560c.nominal_dt
            @test DR.dense_times(c)[1:8:end] == c.times
            @test validate_case(c) === nothing
        end
        @test validate_case(analytic_case(:undamped)) === nothing
        strict = load_config(joinpath(@__DIR__, "..", "config", "strict-irk.toml"))
        @test solver_config(config, :irkgl16).reltol == "1e-13"
        @test solver_config(strict, :dp8).reltol == "1e-13"
        @test solver_config(strict, :irkgl16).reltol == "1e-18"
    end

    @testset "Preflight failures" begin
        c = first(cases)
        bad_state = DuffingCase(c.id, c.preset, c.family, c.parameters, [NaN, 0.0], c.times, c.nominal_dt, c.intended, :production)
        @test_throws ArgumentError validate_case(bad_state)
        wrong_state = DuffingCase(c.id, c.preset, c.family, c.parameters, [0.0], c.times, c.nominal_dt, c.intended, :production)
        @test_throws ArgumentError validate_case(wrong_state)
        wrong_times = DuffingCase(c.id, c.preset, c.family, c.parameters, c.initial, [0.0, 0.0], c.nominal_dt, c.intended, :production)
        @test_throws ArgumentError validate_case(wrong_times)
        @test_throws ArgumentError simulate(c, SolverConfig(method=:invented))
        @test_throws ArgumentError simulate(c, SolverConfig(reltol="0"))
        @test_throws MethodError simulate(c, SolverConfig(); callback=identity)
        @test_throws ArgumentError DR.window_origins(512, 0, 256, 32)
    end

    @testset "Window origin and horizon" begin
        @test isempty(DR.window_origins(511, 256, 256, 32))
        @test DR.window_origins(512, 256, 256, 32) == [255]
        origins = DR.window_origins(2561, 256, 256, 32)
        @test length(origins) == 65
        @test first(origins) == 255
        @test all(o + 256 <= 2560 for o in origins)
        @test (255 + 256) - 255 == 256
        @test all(diff(origins) .== 32)
    end

    @testset "Refinement prefixes, case identity and no-data reporting" begin
        p = DuffingParameters(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        c = DuffingCase("fixture", "fixture", "fixture", p, [0.0, 0.0],
            [i / 8 for i in 0:8], 0.125, Dict("fixture_only" => "true"), :analytic)
        dense = DR.dense_times(c)
        high_case = DR.lift_case(c, BigFloat, dense)
        s = SolverConfig(method=:vern9, precision_bits=256, reltol="1e-24", abstol="1e-24")
        a = TrajectoryResult(high_case, s, high_case.times, zeros(BigFloat, 2, length(dense)), PASS, String[], Dict{String,Any}())
        bstates = copy(a.states)
        bstates[1, 5] = BigFloat("1e-14")
        b = TrajectoryResult(high_case, s, high_case.times, bstates, PASS, String[], Dict{String,Any}())
        v = ValidationConfig()
        reference = DR.assemble_reference(c.id, [a, b, a], 3, [(1, 2), (2, 3)], v)
        @test reference.valid_last == 4
        @test reference.status == UNVERIFIED
        candidate = TrajectoryResult(c, SolverConfig(), c.times, zeros(2, 9), PASS, String[], Dict{String,Any}())
        report = DR.validate_local(candidate, reference, v)
        @test report.valid_last == 1
        complete = DR.assemble_reference(c.id, [a, a, a], 3, [(1, 2), (2, 3)], v)
        @test DR.validate_local(candidate, complete, v).valid_last == 9
        no_reference = ReferenceBundle(c.id, [a], 1, 0, zeros(BigFloat, 2, length(dense)), UNVERIFIED, ["fixture"])
        missing = DR.validate_local(candidate, no_reference, v)
        @test missing.valid_last == 0
        @test missing.metrics["maximum_scaled_error"] == [nothing, nothing]
        changed = DuffingCase(c.id, c.preset, c.family,
            DuffingParameters(-2.0, 0.0, 0.0, 0.0, 1.0, 0.0), c.initial,
            c.times, c.nominal_dt, c.intended, :analytic)
        wrong = TrajectoryResult(changed, SolverConfig(), c.times, zeros(2, 9), PASS, String[], Dict{String,Any}())
        @test_throws ArgumentError DR.validate_local(wrong, complete, v)
        windows = Dict("history" => 4, "forecast" => 4, "stride" => 1)
        sampling = DR.sampling_windows_local(complete, [3, 4], windows, v)
        @test length(sampling) == 2
        @test all(s.status == PASS for s in sampling)
        @test [s.first for s in sampling] == [1, 2]
        @test [s.last for s in sampling] == [8, 9]
        nodes = BigFloat.(1:6)
        polynomial(t) = t^5 / 7 - 2t^3 + one(t) / 11
        interpolation = DataInterpolations.LagrangeInterpolation(polynomial.(nodes), nodes)
        query = BigFloat("3.125")
        @test interpolation(query) isa BigFloat
        @test abs(interpolation(query) - polynomial(query)) <= BigFloat("1e-60")
    end

    @testset "Actual package-backed solves and failure preservation" begin
        c = analytic_case(:driven; duration=1.0, samples=65)
        for method in (:dp8, :irkgl16, :vern9)
            before = copy(c.initial)
            result = simulate(c, SolverConfig(method=method))
            @test result.status == PASS
            @test result.times == c.times
            @test DR.analytic_error(result) <= 1e-12
            @test c.initial == before
            @test result.states !== c.initial
        end
        failed = simulate(analytic_case(:driven), SolverConfig(maxiters=1))
        @test failed.status == FAIL
        @test !isempty(failed.reasons)
        @test length(failed.times) < 2049
        @test haskey(failed.statistics, "retcode")
        measured = DR.measured_solve(c, SolverConfig(), 5)
        @test measured.measurement["samples"] == 5
        @test measured.measurement["evals_per_sample"] == 1
        @test measured.measurement["memory_bytes"] >= 0
    end

    @testset "Analytic forcing, phase and initial conditions" begin
        for kind in (:undamped, :damped, :driven)
            c = analytic_case(kind)
            @test DR.analytic_truth(c, 0.0) ≈ c.initial
            h = 1e-5
            for t in (0.5, 1.25)
                plus = DR.analytic_truth(c, t + h)
                minus = DR.analytic_truth(c, t - h)
                state = DR.analytic_truth(c, t)
                derivative = zeros(2)
                duffing!(derivative, state, c.parameters, t)
                @test (plus .- minus) ./ (2h) ≈ derivative rtol=1e-8 atol=1e-9
            end
        end
    end

    @testset "Precision-preserving Julia/Python storage and rejected corruption" begin
        directory = mktempdir()
        precise = BigFloat("0.1000000000000000000000000000000000000000000000000000000000001"; precision=384)
        strings = DR.precise_strings([precise], 384)
        @test BigFloat(only(strings); precision=384) == precise
        @test_throws ErrorException DR.precise_strings([precise], 256)
        precision_path = joinpath(directory, "precision.h5")
        DR.write_checked_hdf(precision_path) do file, expected, attributes
            DR.put_attributes!(file, Dict("kind" => "roundtrip_fixture", "precision_bits" => 384), attributes)
            DR.put_dataset!(file, "high_precision", strings, expected)
        end
        @test DR.python_verify(precision_path)["status"] == "PASS"
        @test_throws ArgumentError DR.write_checked_hdf((f, e, a) -> nothing, precision_path)

        c = analytic_case(:driven; duration=1.0, samples=65)
        results = [simulate(c, SolverConfig(method=method)) for method in (:dp8, :irkgl16)]
        reports = [ValidationReport(c.id, result.config.method, PASS, 65,
            Dict{String,Any}("fixture_only" => true), String[]) for result in results]
        windows = Dict("history" => 8, "forecast" => 8, "stride" => 4)
        origins = DR.paired_origins(reports[1], reports[2], windows)
        @test length(origins) == 13
        samples = Dict(c.id => [SamplingReport(c.id, origin - 6, origin + 9, PASS,
            Dict{String,Any}("origin_zero_based" => origin), String[]) for origin in origins])
        assignments = Dict(c.id => "train")
        path = joinpath(directory, "training.h5")
        summary = DR.write_training(path, c.preset, :dp8, results, reports, samples, assignments, windows)
        @test summary["windows_by_case"][c.id] == 13
        @test DR.python_verify(path)["status"] == "PASS"
        @test !isfile(joinpath(directory, "ACCEPTED.json"))
        python = get(ENV,"DUFFING_PYTHON","python")
        reader_tests = joinpath(@__DIR__,"test_reader.py")
        reader_evidence = DR.logged_command(`$python $reader_tests $path`,joinpath(directory,"reader-contract.log"))
        @test reader_evidence["status"] == "PASS"
        damaged = joinpath(directory, "corrupted.h5")
        cp(path, damaged)
        HDF5.h5open(damaged, "r+") do file
            file["trajectories/driven/position"][1] = 12345.0
        end
        @test DR.python_verify(damaged)["status"] == "FAIL"
    end

    @testset "Checksum identity and checkpoint rejection" begin
        strings = ["", "0.1000000000000000000000001", "quote\" and newline\n", "α"]
        @test DR.dataset_digest(strings) == bytes2hex(DR.SHA.sha256(String(DR.JSON3.write(strings))))
        numbers = [0.0, -0.0, 0.1, 1e100]
        @test DR.dataset_digest(numbers) == bytes2hex(DR.SHA.sha256(Vector{UInt8}(reinterpret(UInt8,htol.(reinterpret(UInt64,numbers))))))
        directory = mktempdir()
        identity = Dict("source"=>"fixture", "configuration"=>"fixture")
        path = joinpath(directory,"stage.bin")
        payload = (values=[BigFloat("0.100000000000000000000000000000001";precision=384)], states=numbers)
        DR.save_stage_checkpoint(path,payload,identity)
        recovered = DR.load_stage_checkpoint(path,identity)
        @test isequal(recovered,payload)
        @test precision(only(recovered.values)) == 384
        @test DR.file_sha256(path) == bytes2hex(DR.SHA.sha256(read(path)))
        @test_throws ErrorException DR.load_stage_checkpoint(path,Dict("source"=>"changed"))
        @test_throws ErrorException DR.save_stage_checkpoint(path,payload,identity)
        open(path,"a") do io
            write(io,UInt8(0))
        end
        @test_throws ErrorException DR.load_stage_checkpoint(path,identity)
        store = DR.new_reference_store(joinpath(directory,"references"))
        @test isempty(store)
        @test !haskey(store,"unknown")
        other = deepcopy(first(cases))
        other.initial[1] = nextfloat(other.initial[1])
        @test DR.reference_key(first(cases),config) != DR.reference_key(other,config)
        damaged = DR.JSON3.read(read(joinpath(store.directory,"references.json"),String),Dict{String,Any})
        damaged["source_identity"]["julia"] = "incompatible"
        DR.write_json(joinpath(store.directory,"references.json"),damaged;replace_existing=true)
        @test_throws ErrorException DR.load_reference_store(store.directory)
    end

    @testset "Baseline protection and all-rule evidence" begin
        directory = mktempdir()
        path = joinpath(directory, "baseline.json")
        identity = DR.baseline_identity(config)
        DR.write_json(path, Dict("identity" => identity))
        @test DR.check_baseline(config; path) == path
        different = copy(identity)
        different["production_bits"] = 32
        DR.write_json(path, Dict("identity" => different); replace_existing=true)
        @test_throws ArgumentError DR.check_baseline(config; path)
        context = (provenance=Dict("source_fingerprint" => "test-fixture"), benchmarks=nothing)
        evidence = DR.compliance_evidence(FAIL, UNVERIFIED, UNVERIFIED, context)
        @test evidence["rule_count"] == 46
        @test length(unique(row["rule"] for row in evidence["rules"])) == 46
        @test only(filter(row -> row["rule"] == "8.1", evidence["rules"]))["status"] == "BLOCKED"
    end
end
