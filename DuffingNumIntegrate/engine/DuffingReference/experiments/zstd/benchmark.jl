using HDF5, H5Zzstd, JSON3, SHA, Statistics, Dates

function load_fixture(directory)
    fixture = JSON3.read(read(joinpath(directory, "fixture.json"), String))
    return [(name=String(d.name), bits=Int(d.precision_bits), values=String.(d.values),
        sha256=String(d.sha256)) for d in fixture.datasets]
end

function pack_decimal(values)
    width = maximum(ncodeunits, values)
    bytes = zeros(UInt8, width, length(values))
    for (j, value) in enumerate(values)
        isascii(value) && !occursin('\0', value) || error("Only non-NUL ASCII decimal records are accepted")
        length(codeunits(value)) <= width || error("Record truncation")
        bytes[1:ncodeunits(value), j] = codeunits(value)
    end
    return bytes
end

function unpack_decimal(bytes)
    values = String[]
    for column in eachcol(bytes)
        stop = findfirst(iszero, column)
        last = isnothing(stop) ? length(column) : stop - 1
        all(iszero, @view column[last+1:end]) || error("Invalid record padding")
        push!(values, String(Vector{UInt8}(@view column[1:last])))
    end
    return values
end

function write_variant(path, fixture, packed, variant)
    ispath(path) && error("Refusing to overwrite $path")
    h5open(path, "w") do file
        attributes(file)["encoding"] = variant.codec == "vlen" ? "decimal_vlen_ascii" : "decimal_ascii_zero_padded_columns"
        for (i, item) in enumerate(fixture)
            if variant.codec == "vlen"
                file[item.name] = item.values
                dataset = file[item.name]
            else
                bytes = packed[i]
                chunks = (size(bytes, 1), min(1024, size(bytes, 2)))
                if variant.codec == "zstd"
                    dataset = create_dataset(file, item.name, UInt8, size(bytes);
                        chunk=chunks, filters=H5Zzstd.ZstdFilter(variant.level))
                elseif variant.codec == "deflate"
                    dataset = create_dataset(file, item.name, UInt8, size(bytes);
                        chunk=chunks, deflate=variant.level)
                else
                    dataset = create_dataset(file, item.name, UInt8, size(bytes))
                end
                write(dataset, bytes)
            end
            try
                attributes(dataset)["precision_bits"] = item.bits
                attributes(dataset)["sha256"] = item.sha256
            finally
                close(dataset)
            end
        end
    end
end

function read_variant(path, fixture, variant)
    return h5open(path, "r") do file
        [begin
            dataset = HDF5.open_dataset(file, item.name)
            try
                read(dataset)
            finally
                close(dataset)
            end
        end for item in fixture]
    end
end

function verify_values(actual, fixture, variant)
    for (data, expected) in zip(actual, fixture)
        values = variant.codec == "vlen" ? data : unpack_decimal(data)
        values == expected.values || error("Decimal mismatch")
        bytes2hex(sha256(join(values, "\n"))) == expected.sha256 || error("Checksum mismatch")
        setprecision(BigFloat, expected.bits) do
            for (a, b) in zip(values, expected.values)
                x, y = parse(BigFloat, a), parse(BigFloat, b)
                isequal(x, y) && precision(x) == expected.bits || error("BigFloat recovery mismatch")
            end
        end
    end
end

function inverse_check(directory)
    fixture = load_fixture(directory)
    variant = (name="python_inverse", codec="zstd", level=3)
    actual = read_variant(joinpath(directory, "python-written-zstd.h5"), fixture, variant)
    verify_values(actual, fixture, variant)
    write(joinpath(directory, "julia-inverse-verification.json"), JSON3.write((status="PASS",
        datasets=length(fixture), values=sum(length(d.values) for d in fixture))))
    println("Python-to-Julia exact recovery: PASS")
end

function main(directory)
    Base.JLOptions().fast_math == 2 || error("Run with --math-mode=ieee")
    isfile(joinpath(directory, "results.json")) && error("Experiment already exists")
    fixture = load_fixture(directory)
    variants = [(name="vlen_uncompressed", codec="vlen", level=0),
        (name="bytes_uncompressed", codec="none", level=0),
        (name="bytes_deflate_1", codec="deflate", level=1),
        [(name="bytes_zstd_$level", codec="zstd", level=level) for level in (1, 3, 6, 9)]...]
    pack_decimal(["0.0", "-1.25"]) # Compile packing separately.
    packing = @timed [pack_decimal(d.values) for d in fixture]
    packed = packing.value
    results = []
    for variant in variants
        # Warm actual shapes and package paths before measuring; artifacts are retained.
        warm_path = joinpath(directory, variant.name * "_warm.h5")
        write_variant(warm_path, fixture, packed, variant)
        verify_values(read_variant(warm_path, fixture, variant), fixture, variant)
        writes, reads, checks = Float64[], Float64[], Float64[]
        write_allocations, read_allocations = Int[], Int[]
        measured_path = ""
        for repetition in 1:3
            measured_path = joinpath(directory, variant.name * "_$repetition.h5")
            GC.gc()
            timing = @timed write_variant(measured_path, fixture, packed, variant)
            push!(writes, timing.time); push!(write_allocations, timing.bytes)
            GC.gc()
            timing = @timed read_variant(measured_path, fixture, variant)
            push!(reads, timing.time); push!(read_allocations, timing.bytes)
            push!(checks, @elapsed verify_values(timing.value, fixture, variant))
        end
        row = Dict("name"=>variant.name, "codec"=>variant.codec, "level"=>variant.level,
            "file"=>basename(measured_path), "file_bytes"=>filesize(measured_path),
            "write_seconds"=>writes, "read_seconds"=>reads, "verification_seconds"=>checks,
            "median_write_seconds"=>median(writes), "median_read_seconds"=>median(reads),
            "median_verification_seconds"=>median(checks),
            "median_write_allocated_bytes"=>median(write_allocations),
            "median_read_allocated_bytes"=>median(read_allocations), "exact_recovery"=>"PASS")
        push!(results, row)
        println(JSON3.write(row)); flush(stdout)
    end
    result = Dict("status"=>"PASS", "julia_version"=>string(VERSION), "threads"=>Threads.nthreads(),
        "timestamp_utc"=>string(Dates.now(Dates.UTC)), "variants"=>results,
        "packing_seconds"=>packing.time, "packing_allocated_bytes"=>packing.bytes,
        "padded_payload_bytes"=>sum(length, packed), "datasets"=>length(fixture),
        "values"=>sum(length(d.values) for d in fixture), "samples_per_variant"=>3,
        "timing_scope"=>"Warmed writes include file close and metadata; reads return stored arrays. Packing, decimal parsing and digest checks are separately recorded. No fsync or cold-cache claim; no ODE solves. Experimental encoding, not production schema v1.")
    open(joinpath(directory, "results.json"), "w") do io
        JSON3.pretty(io, result)
    end
end

function reconstruct(values, fixture)
    return [setprecision(BigFloat, item.bits) do
        parse.(BigFloat, records)
    end for (records, item) in zip(values, fixture)]
end

function reconstruction_profile(directory)
    fixture = load_fixture(directory)
    report = JSON3.read(read(joinpath(directory, "results.json"), String))
    expected = reconstruct([item.values for item in fixture], fixture)
    rows = []
    for item in filter(v -> v.name in ("vlen_uncompressed", "bytes_zstd_1"), report.variants)
        timings = []
        for repetition in 0:3
            GC.gc()
            raw = @timed read_variant(joinpath(directory, item.file), fixture, item)
            decoded = @timed (item.codec == "vlen" ? raw.value : unpack_decimal.(raw.value))
            recovered = @timed reconstruct(decoded.value, fixture)
            isequal(recovered.value, expected) || error("Recovered numeric values differ")
            for (values, original) in zip(recovered.value, fixture)
                all(precision(x) == original.bits for x in values) || error("Lost precision metadata")
            end
            repetition == 0 && continue
            push!(timings, Dict("read_seconds"=>raw.time, "decode_seconds"=>decoded.time,
                "parse_seconds"=>recovered.time, "parse_allocated_bytes"=>recovered.bytes,
                "recover_seconds"=>raw.time + decoded.time + recovered.time))
        end
        push!(rows, Dict("name"=>String(item.name), "samples"=>timings,
            "median_recover_seconds"=>median(t["recover_seconds"] for t in timings),
            "median_read_seconds"=>median(t["read_seconds"] for t in timings),
            "median_decode_seconds"=>median(t["decode_seconds"] for t in timings),
            "median_parse_seconds"=>median(t["parse_seconds"] for t in timings), "status"=>"PASS"))
    end
    open(joinpath(directory, "reconstruction-profile.json"), "w") do io
        JSON3.pretty(io, Dict("status"=>"PASS", "variants"=>rows,
            "scope"=>"Three warmed samples per encoding; includes read, record decoding and one BigFloat parse per value; equality/precision checks outside timing; expected numeric values constructed once."))
    end
    println(JSON3.write(rows))
end

length(ARGS) in (1, 2) || error("Usage: benchmark.jl DIRECTORY [inverse|profile]")
if length(ARGS) == 1
    main(abspath(ARGS[1]))
elseif ARGS[2] == "inverse"
    inverse_check(abspath(ARGS[1]))
elseif ARGS[2] == "profile"
    reconstruction_profile(abspath(ARGS[1]))
else
    error("Unknown experiment action")
end
