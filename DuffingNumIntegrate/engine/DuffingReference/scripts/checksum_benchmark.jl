using SHA, JSON3, Statistics

function measured(f)
    f()
    timings = [@timed f() for _ in 1:3]
    return Dict("seconds"=>[t.time for t in timings], "median_seconds"=>median(t.time for t in timings),
        "median_allocated_bytes"=>median(t.bytes for t in timings), "value"=>last(timings).value)
end

function main(fixture_path, output)
    fixture = JSON3.read(read(fixture_path, String))
    values = String.(first(fixture.datasets).values)
    payload = String(JSON3.write(values))
    bytes = collect(codeunits(payload))
    rows = Dict{String,Any}[]
    for (name, f) in (("json_encoding", () -> String(JSON3.write(values))),
        ("sha_string", () -> bytes2hex(sha256(payload))),
        ("sha_byte_vector", () -> bytes2hex(sha256(bytes))),
        ("sha_stream", () -> bytes2hex(sha256(IOBuffer(bytes)))),
        ("sha_with_byte_conversion", () -> bytes2hex(sha256(collect(codeunits(payload))))))
        result = measured(f)
        name == "json_encoding" || result["value"] == bytes2hex(sha256(bytes)) || error("Digest changed")
        delete!(result, "value")
        result["name"] = name
        push!(rows, result)
        println(JSON3.write(result)); flush(stdout)
    end
    report = Dict("status"=>"PASS", "values"=>length(values), "payload_bytes"=>length(bytes),
        "sha256"=>bytes2hex(sha256(bytes)), "rows"=>rows,
        "julia"=>string(VERSION), "bounds_check"=>Int(Base.JLOptions().check_bounds),
        "math_mode"=>Int(Base.JLOptions().fast_math))
    open(output, "w") do io
        JSON3.pretty(io, report)
    end
end

main(ARGS[1], ARGS[2])
