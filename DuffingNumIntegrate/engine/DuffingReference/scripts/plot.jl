using DuffingReference, CairoMakie, Serialization, JSON3, SHA

function save_pair(figure, directory, name, files)
    for extension in ("png", "svg")
        path = joinpath(directory, name * "." * extension)
        isfile(path) && error("Refusing to overwrite figure $path")
        save(path, figure)
        push!(files, Dict("path" => "figures/" * basename(path),
            "sha256" => bytes2hex(sha256(read(path)))))
    end
end

function main(directory)
    results, reports, sampling, benchmarks, curves = deserialize(joinpath(directory, "plot-input.bin"))
    target = joinpath(directory, "figures")
    mkpath(target)
    files = Dict{String,String}[]
    ids = sort!(unique(r.case.id for r in results))
    selected = String[]
    for preset in sort!(unique(r.case.preset for r in results))
        group = [id for id in ids if any(r.case.id == id && r.case.preset == preset for r in results)]
        isempty(group) || append!(selected, unique([first(group), last(group)]))
    end
    colors = Dict(:dp8 => :royalblue, :irkgl16 => :darkorange)
    for kind in (:trajectory, :phase, :error)
        figure = Figure(size=(1200, 800), fontsize=14)
        for (index, id) in enumerate(selected)
            cell = (div(index - 1, 2) + 1, mod(index - 1, 2) + 1)
            axis = Axis(figure[cell...], title=id,
                xlabel=kind == :phase ? "Position x" : "Nondimensional time",
                ylabel=kind == :phase ? "Velocity v" : kind == :error ? "Error / acceptance scale" : "Position x",
                yscale=kind == :error ? log10 : identity)
            for result in filter(r -> r.case.id == id, results)
                method = result.config.method
                if kind == :trajectory
                    lines!(axis, result.times, result.states[1, :]; color=colors[method], label=string(method))
                elseif kind == :phase
                    lines!(axis, result.states[1, :], result.states[2, :]; color=colors[method], label=string(method))
                else
                    curve = only(filter(c -> c["case_id"] == id && c["method"] == string(method), curves))
                    for component in 1:2
                        values = [isfinite(x) ? max(x, 1e-20) : NaN for x in curve["scaled_errors"][component, :]]
                        lines!(axis, curve["time"], values; color=colors[method],
                            linestyle=component == 1 ? :solid : :dash,
                            label="$(method) $(component == 1 ? "x" : "v")")
                    end
                    hlines!(axis, [0.99]; color=:black, linestyle=:dot)
                end
            end
            axislegend(axis; position=:rt, labelsize=11)
        end
        save_pair(figure, target, string(kind), files)
    end
    coverage = Figure(size=(1500, 600), fontsize=13)
    axis = Axis(coverage[1, 1], xlabel="Case (all attempted cases retained)", ylabel="Samplewise verified forcing periods",
        xticks=(1:length(ids), ids), xticklabelrotation=pi / 2)
    for (offset, method) in ((-0.2, :dp8), (0.2, :irkgl16))
        durations = [begin
            matches = filter(r -> r.case_id == id && r.method == method, reports)
            if isempty(matches)
                0.0
            else
                result = first(filter(r -> r.case.id == id && r.config.method == method, results))
                samples_per_period = round(Int, (2pi / result.case.parameters.omega) / result.case.nominal_dt)
                max(only(matches).valid_last - 1, 0) / samples_per_period
            end
        end for id in ids]
        barplot!(axis, collect(1:length(ids)) .+ offset, durations; width=0.35, color=colors[method], label=string(method))
    end
    axislegend(axis)
    save_pair(coverage, target, "coverage", files)
    diagnostics = Figure(size=(1200, 600), fontsize=13)
    interpolation_axis = Axis(diagnostics[1, 1], xlabel="Case index", ylabel="Max normalized reconstruction error", yscale=log10)
    spectrum_axis = Axis(diagnostics[1, 2], xlabel="Case index", ylabel="Max high-frequency power fraction", yscale=log10)
    reconstruction, spectrum = Float64[], Float64[]
    for id in ids
        rows = get(sampling, id, DuffingReference.SamplingReport[])
        push!(reconstruction, isempty(rows) ? NaN : maximum(maximum(parse.(Float64, r.metrics["reconstruction_normalized"])) for r in rows))
        push!(spectrum, isempty(rows) ? NaN : maximum(maximum(vcat(r.metrics["spectral_fraction_1024"], r.metrics["spectral_fraction_2048"])) for r in rows))
    end
    scatter!(interpolation_axis, 1:length(ids), max.(reconstruction, 1e-20))
    scatter!(spectrum_axis, 1:length(ids), max.(spectrum, 1e-20))
    hlines!(interpolation_axis, [1e-6]; color=:red, linestyle=:dash)
    hlines!(spectrum_axis, [1e-6]; color=:red, linestyle=:dash)
    save_pair(diagnostics, target, "sampling", files)
    if !isnothing(benchmarks)
        figure = Figure(size=(1200, 800), fontsize=13)
        benchmark_ids = sort!(unique(row["case_id"] for row in benchmarks.rows if get(row, "bits", 0) == 53))
        for (index, id) in enumerate(benchmark_ids)
            axis = Axis(figure[div(index - 1, 2) + 1, mod(index - 1, 2) + 1],
                title=id * " — two-period sampled solves", xlabel="Maximum error / acceptance scale",
                ylabel="Median solve time (s)", xscale=log10, yscale=log10)
            for method in (:dp8, :irkgl16)
                rows = filter(row -> row["case_id"] == id && row["bits"] == 53 &&
                    row["periods"] == 2 && row["method"] == string(method) && !isnothing(row["measurement"]) &&
                    get(row["validation"].metrics, "compared_samples", 0) == get(row["validation"].metrics, "requested_samples", -1), benchmarks.rows)
                errors = [max(maximum(parse.(Float64, row["validation"].metrics["maximum_scaled_error"])), 1e-20) for row in rows]
                times = [row["measurement"]["median_seconds"] for row in rows]
                scatterlines!(axis, errors, times; color=colors[method], label=string(method))
            end
            vlines!(axis, [0.99]; color=:black, linestyle=:dash)
            axislegend(axis)
        end
        save_pair(figure, target, "work_precision", files)
    end
    open(joinpath(directory, "figures.json"), "w") do io
        JSON3.pretty(io, files)
    end
    println("Generated ", length(files), " scientific figure files")
end

main(only(ARGS))
