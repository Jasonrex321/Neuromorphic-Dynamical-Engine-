"""Explicitly owned precision workers. Jobs are fetched synchronously, never overlapped."""
mutable struct PrecisionWorkers
    ids::Dict{Int,Int}
end
PrecisionWorkers() = PrecisionWorkers(Dict{Int,Int}())

function initialize_worker(bits::Int)
    require_ieee()
    bits >= 128 || throw(ArgumentError("Invalid worker precision"))
    setprecision(BigFloat, bits)
    LinearAlgebra.BLAS.set_num_threads(1)
    return (pid=getpid(), bits=precision(BigFloat))
end

function precision_worker!(pool::PrecisionWorkers, bits::Int)
    if !haskey(pool.ids, bits)
        project = dirname(Base.active_project())
        flags = Cmd(["--project=$project", "--startup-file=no", "--threads=1",
            "--compiled-modules=existing", "--math-mode=ieee", "--check-bounds=yes"])
        pid = only(Distributed.addprocs(1; exeflags=flags))
        pool.ids[bits] = pid
        Distributed.remotecall_eval(Main, [pid], quote
            using DuffingReference
            DuffingReference.initialize_worker($bits)
        end)
    end
    return pool.ids[bits]
end

function remote_job(pool::PrecisionWorkers, bits::Int, action::Symbol, args...)
    pid = precision_worker!(pool, bits)
    return Distributed.remotecall_fetch(worker_dispatch, pid, action, args)
end

function close_workers!(pool::PrecisionWorkers)
    isempty(pool.ids) || Distributed.rmprocs(collect(values(pool.ids)))
    empty!(pool.ids)
    return nothing
end

function with_workers(f::Function)
    pool = PrecisionWorkers()
    try
        return f(pool)
    finally
        close_workers!(pool)
    end
end

isolated_job(action::Symbol, args::Tuple; bits=512) =
    with_workers(pool -> remote_job(pool, bits, action, args...))

function worker_dispatch(action::Symbol, args::Tuple)
    require_ieee()
    if action == :simulate
        c, config, times = length(args) == 2 ? (args[1], args[2], args[1].times) : args
        return _simulate_local(lift_case(c, BigFloat, times), config)
    elseif action == :assemble_reference
        return assemble_reference(args...)
    elseif action == :validate
        return validate_local(args...)
    elseif action == :sampling
        return sampling_windows_local(args...)
    elseif action == :qualify_big
        return physical_qualification_local(args...)
    elseif action == :crosscheck
        return reference_crosscheck_local(args...)
    elseif action == :sensitivity
        return intended_sensitivity_local(args...)
    elseif action == :benchmark_big
        return benchmark_big_local(args...)
    elseif action == :repeat
        return repeat_check_local(args...)
    elseif action == :plot_data
        return plot_data_local(args...)
    end
    throw(ArgumentError("Unknown worker action $action"))
end
