
using Libdl

# Reproduce the numerical operations of the original NumPy/SciPy reference.
# MKL and UCRT are used only here. The Duffing models use ESNCell and Julia BLAS.
const CBLAS_ROW_MAJOR = 101
const CBLAS_COLUMN_MAJOR = 102
const CBLAS_NO_TRANSPOSE = 111
const CBLAS_UPPER = 121

function mkl_row_matvec(dgemv, row_storage, input)
    columns, rows = size(row_storage)
    output = zeros(rows)
    ccall(dgemv, Cvoid, (Cint, Cint, Cint, Cint, Cdouble, Ptr{Cdouble}, Cint,
        Ptr{Cdouble}, Cint, Cdouble, Ptr{Cdouble}, Cint),
        CBLAS_ROW_MAJOR, CBLAS_NO_TRANSPOSE, rows, columns, 1.0, row_storage, columns,
        input, 1, 0.0, output, 1)
    return output
end

function mkl_reference_readout(library, design, target)
    row_storage = permutedims(design)
    samples, features = size(row_storage)
    gram = zeros(features, features)
    syrk = dlsym(library, :cblas_dsyrk)
    ccall(syrk, Cvoid, (Cint, Cint, Cint, Cint, Cint, Cdouble, Ptr{Cdouble}, Cint,
        Cdouble, Ptr{Cdouble}, Cint),
        CBLAS_ROW_MAJOR, CBLAS_UPPER, CBLAS_NO_TRANSPOSE, features, samples, 1.0,
        row_storage, samples, 0.0, gram, features)
    # The row-major upper triangle occupies Julia's lower triangle.
    for j in 1:features
        gram[j, j] += 1e-8
        for i in 1:j-1
            gram[i, j] = gram[j, i]
        end
    end
    rhs = mkl_row_matvec(dlsym(library, :cblas_dgemv), row_storage, target)
    pivots = zeros(Cint, features)
    sysv = dlsym(library, :LAPACKE_dsysv)
    info = ccall(sysv, Cint, (Cint, Cchar, Cint, Cint, Ptr{Cdouble}, Cint,
        Ptr{Cint}, Ptr{Cdouble}, Cint),
        CBLAS_COLUMN_MAJOR, 'U', features, 1, gram, features, pivots, rhs, features)
    iszero(info) || error("Mackey–Glass ridge solve failed: LAPACKE_dsysv returned $info")
    return rhs
end

function published_qt(z)
    mass = 9.1093837e-31
    hbar = 1.054571817e-34
    charge = 1.60217663e-19
    barrier = 30.0
    width = 0.5hbar / sqrt(2mass * charge * barrier)
    energy = 3z
    energy <= 0 && return 0.0
    energy == barrier && return 16 / 17
    offset = energy - barrier
    argument = sqrt(2.0 * (mass * charge) * abs(offset)) / hbar * width
    factor = barrier^2 / (4.0 * energy * offset)
    if offset < 0
        wave = ccall((:sinh, "ucrtbase"), Cdouble, (Cdouble,), argument)
        return 1.0 / (1.0 - factor * wave^2)
    end
    wave = ccall((:sin, "ucrtbase"), Cdouble, (Cdouble,), argument)
    return 1.0 / (1.0 + factor * wave^2)
end

function mackey_published_qt(mkl_path, input_matrix, reservoir_matrix, data, horizon)
    Sys.iswindows() || error("The captured NumPy/SciPy fixture requires Windows UCRT")
    library = dlopen(mkl_path)
    try
        ccall(dlsym(library, :MKL_Set_Num_Threads), Cvoid, (Cint,), 1)
        dgemv = dlsym(library, :cblas_dgemv)
        ddot = dlsym(library, :cblas_ddot)
        input_rows = permutedims(input_matrix)
        reservoir_rows = permutedims(reservoir_matrix)
        units = size(reservoir_matrix, 1)
        function advance(state, position)
            field = mkl_row_matvec(dgemv, input_rows, [1.0, position]) +
                mkl_row_matvec(dgemv, reservoir_rows, state)
            return 0.7 .* state .+ 0.3 .* published_qt.(field)
        end
        state = zeros(units)
        design = Matrix{Float64}(undef, units + 2, 1900)
        for t in 1:2000
            position = data[t]
            state = advance(state, position)
            t > 100 && (design[:, t - 100] .= vcat(1.0, position, state))
        end
        readout = mkl_reference_readout(library, design, data[102:2001])
        position = data[2001]
        forecast = Vector{Float64}(undef, horizon)
        for t in eachindex(forecast)
            state = advance(state, position)
            input = vcat(1.0, position, state)
            position = ccall(ddot, Cdouble, (Cint, Ptr{Cdouble}, Cint,
                Ptr{Cdouble}, Cint), length(readout), readout, 1, input, 1)
            forecast[t] = position
        end
        return forecast
    finally
        dlclose(library)
    end
end
