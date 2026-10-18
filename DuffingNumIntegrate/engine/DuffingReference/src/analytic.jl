function analytic_case(kind::Symbol; duration=20.0, samples=2049)
    kind in (:undamped, :damped, :driven, :equilibrium_minus, :equilibrium_zero, :equilibrium_plus) ||
        throw(ArgumentError("Unknown analytic test $kind"))
    equilibrium = startswith(string(kind), "equilibrium")
    alpha = equilibrium ? 1.0 : kind == :undamped ? -1.0 : -2.0
    beta = equilibrium ? 1.0 : 0.0
    delta = kind == :undamped ? 0.0 : 0.2
    amplitude = kind == :driven ? 0.3 : 0.0
    phase = kind == :driven ? pi / 3 : 0.0
    parameters = DuffingParameters(alpha, beta, delta, amplitude, 1.2, phase)
    initial = equilibrium ? [kind == :equilibrium_minus ? -1.0 : kind == :equilibrium_plus ? 1.0 : 0.0, 0.0] : [0.7, -0.2]
    times = [k * (duration / (samples - 1)) for k in 0:(samples - 1)]
    intended = Dict("test" => string(kind))
    return DuffingCase(string(kind), "analytic", string(kind), parameters, initial,
        times, duration / (samples - 1), intended, :analytic)
end

"""Independent closed-form linear response, including the initial-condition correction."""
function analytic_truth(c::DuffingCase{T}, t) where T
    p = c.parameters
    if startswith(c.id, "equilibrium")
        return copy(c.initial)
    end
    p.beta == 0 && p.alpha < 0 || throw(ArgumentError("Analytic truth requires a stable linear oscillator"))
    k = -p.alpha
    gamma = p.delta / 2
    nu = sqrt(k - gamma^2)
    function particular(s)
        p.amplitude == 0 && return (zero(T), zero(T))
        q = k - p.omega^2
        denominator = q^2 + (p.delta * p.omega)^2
        C = p.amplitude * q / denominator
        D = p.amplitude * p.delta * p.omega / denominator
        theta = p.omega * s + p.phase
        return (C * cos(theta) + D * sin(theta), p.omega * (-C * sin(theta) + D * cos(theta)))
    end
    xp0, vp0 = particular(zero(T))
    h0 = c.initial[1] - xp0
    h1 = (c.initial[2] - vp0 + gamma * h0) / nu
    z = h0 * cos(nu * t) + h1 * sin(nu * t)
    dz = nu * (-h0 * sin(nu * t) + h1 * cos(nu * t))
    xp, vp = particular(t)
    return [xp + exp(-gamma * t) * z, vp + exp(-gamma * t) * (dz - gamma * z)]
end

function analytic_error(result::TrajectoryResult{T}) where T
    result.status == PASS || return T(Inf)
    error = zero(T)
    for (i, t) in enumerate(result.times)
        truth = analytic_truth(result.case, t)
        for j in 1:2
            error = max(error, abs(result.states[j, i] - truth[j]) / (one(T) + abs(truth[j])))
        end
    end
    return error
end
