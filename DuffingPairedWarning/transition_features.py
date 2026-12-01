"""Causal Duffing forecasts using first and second derivatives of the flow."""

from time import perf_counter

import experiment as base
import numpy as np
import physics_timing_warning as physics
from numpy.polynomial import chebyshev as cheb


ANGLE_STEP = 2 * np.pi / 16
PARTICLES = physics.normal_nodes(4)
COLLOCATION_RADIUS = 2.5
NODES = np.cos((2 * np.arange(4) + 1) * np.pi / 8)
TO_COEFFICIENTS = np.linalg.inv(cheb.chebvander(NODES, 3))
DERIVATIVES = np.array([[cheb.chebval(0, cheb.chebder(row, m=order)) / COLLOCATION_RADIUS**order
                         for row in np.eye(4)] for order in range(3)]) @ TO_COEFFICIENTS
FUNCTIONALS = np.stack([np.outer(DERIVATIVES[i], DERIVATIVES[j]).ravel()
                       for i, j in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))], axis=1)
COLLOCATION = COLLOCATION_RADIUS * np.stack(np.meshgrid(NODES, NODES, indexing="ij"), axis=-1).reshape(16, 2)


def advance(state, phase, config, substeps, derivatives=False):
    """Advance one sensor tick. Column 0 is the reference in derivative mode."""
    damping, drive, frequency = config
    delta = ANGLE_STEP / substeps
    step = delta / frequency

    def rhs(values, force):
        x, v = values[:, 0], values[:, 1]
        if not derivatives:
            return np.stack((v, x - x**3 - damping * v + force), axis=1)
        result = np.empty_like(values)
        result[:, 0] = v
        reference = x[:, 0]
        result[:, 1, 0] = reference - reference**3 - damping * v[:, 0] + force
        result[:, 1, 1:] = (1 - 3 * reference[:, None]**2) * x[:, 1:] - damping * v[:, 1:]
        if x.shape[1] == 6:
            products = x[:, [1, 1, 2]] * x[:, [1, 2, 2]]
            result[:, 1, 3:] -= 6 * reference[:, None] * products
        return result

    for index in range(substeps):
        angle = phase + index * delta
        f0 = drive * np.cos(angle)
        half = drive * np.cos(angle + delta / 2)
        f1 = drive * np.cos(angle + delta)
        a = rhs(state, f0)
        b = rhs(state + step / 2 * a, half)
        c = rhs(state + step / 2 * b, half)
        d = rhs(state + step * c, f1)
        state = state + step / 6 * (a + 2 * b + 2 * c + d)
    return state


def integrate(initial, config, substeps=24):
    states = np.empty((len(initial), base.TICKS, 2))
    states[:, 0] = initial[:, :2]
    for tick in range(1, base.TICKS):
        angle = initial[:, 2] + (tick - 1) * ANGLE_STEP
        states[:, tick] = advance(states[:, tick - 1], angle, config, substeps)
    return states


def posterior(observed, phase, config, noise_std, prior):
    """Extended Kalman filter using the configured equation and causal readings."""
    mean = np.broadcast_to(prior[0], (len(observed), 2)).copy()
    covariance = np.broadcast_to(prior[1], (len(observed), 2, 2)).copy()
    identity = np.eye(2)
    for index, offset in enumerate(base.HISTORY_OFFSETS):
        gain = covariance[:, :, 0] / (covariance[:, 0, 0] + noise_std**2)[:, None]
        mean += (observed[:, index] - mean[:, 0])[:, None] * gain
        update = np.broadcast_to(identity, covariance.shape).copy()
        update[:, :, 0] -= gain
        covariance = update @ covariance @ update.transpose(0, 2, 1)
        covariance += noise_std**2 * gain[:, :, None] * gain[:, None, :]
        if offset < 0:
            initialized = np.concatenate((mean[:, :, None], np.broadcast_to(identity, covariance.shape)), axis=2)
            propagated = advance(initialized, phase + offset * ANGLE_STEP, config, 4, derivatives=True)
            mean, jacobian = propagated[:, :, 0], propagated[:, :, 1:]
            covariance = jacobian @ covariance @ jacobian.transpose(0, 2, 1)
    return mean, (covariance + covariance.transpose(0, 2, 1)) / 2


def forecast(mean, covariance, phase, well, config, reference=False):
    """Sample one posterior consistently across linear, quadratic and Chebyshev models."""
    chol = np.linalg.cholesky(covariance + 1e-10 * np.eye(2))
    nodes = PARTICLES
    particles = mean[:, :, None] + chol @ nodes.T
    polynomial = np.column_stack((nodes, 0.5 * nodes[:, 0]**2, nodes[:, 0] * nodes[:, 1],
                                  0.5 * nodes[:, 1]**2)).T
    mapped = np.zeros((len(mean), 2, 6))
    mapped[:, :, 0] = mean
    mapped[:, :, 1:3] = chol
    collocation = mean[:, :, None] + chol @ COLLOCATION.T
    initial_core = physics.visit(particles[:, 0], well[:, None])
    target = -well[:, None]
    names = ["stm", "stt", "cheb_stt"] + (["direct"] if reference else [])
    last = {name: initial_core.copy() for name in names}
    first = {name: np.zeros(initial_core.shape, dtype=np.int8) for name in names}
    position = []
    variational_seconds = chebyshev_seconds = 0.
    for tick in base.FORECAST_OFFSETS:
        angle = phase + (tick - 1) * ANGLE_STEP
        started = perf_counter()
        mapped = advance(mapped, angle, config, 4, derivatives=True)
        central = mapped[:, 0, :1]
        linear = central + mapped[:, 0, 1:3] @ polynomial[:2]
        quadratic = linear + mapped[:, 0, 3:] @ polynomial[2:]
        variational_seconds += perf_counter() - started
        started = perf_counter()
        collocation = advance(collocation, angle[:, None], config, 4)
        coefficients = collocation[:, 0] @ FUNCTIONALS
        approximated = central + coefficients @ polynomial
        chebyshev_seconds += perf_counter() - started
        position.append(central[:, 0])
        forecasts = {"stm": linear, "stt": quadratic, "cheb_stt": approximated}
        if reference:
            particles = advance(particles, angle[:, None], config, 4)
            forecasts["direct"] = particles[:, 0]
        for name, values in forecasts.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite forecast in {name}")
            last[name], first[name] = physics.record_entry(values, last[name], first[name], target, tick)
    probabilities = {name: np.column_stack((((ticks > 0) & (ticks < base.LEAD_MIN)).mean(axis=1),
                                            (ticks >= base.LEAD_MIN).mean(axis=1), (ticks == 0).mean(axis=1)))
                     for name, ticks in first.items()}
    for probability in probabilities.values():
        np.testing.assert_array_equal(probability.sum(axis=1), 1.)
    return np.column_stack(position), probabilities, (variational_seconds, chebyshev_seconds)


def verify():
    nominal = (0.20, 0.30, 1.20)
    initial = np.array([[-1., 1., 0.], [1., -1., np.pi]])
    ref = base.integrate(initial[:, :2], initial[:, 2], base.TICKS)
    np.testing.assert_allclose(integrate(initial, nominal), ref, atol=2e-10, rtol=0)
    x, y = COLLOCATION.T
    exact_polynomial = 2. + 3. * x - 4. * y + 2. * x**2 + 9. * x * y - 0.7 * y**2 + x**3 + x**2 * y**3
    np.testing.assert_allclose(exact_polynomial @ FUNCTIONALS, [3., -4., 4., 9., -1.4], atol=5e-13, rtol=0)
    coefficients = np.zeros((2, 2, 6))
    coefficients[:, :, 0] = initial[:, :2]
    coefficients[:, :, 1:3] = np.eye(2)
    shifted = initial[:, :2] + 0.001 * np.array([[0.6, -1.], [-1., -0.5]])
    perturbation = shifted - initial[:, :2]
    for tick in range(12):
        phase = initial[:, 2] + ANGLE_STEP * tick
        coefficients = advance(coefficients, phase, nominal, 24, derivatives=True)
        shifted = advance(shifted, phase, nominal, 24)
    determinant_error = np.max(np.abs(np.linalg.det(coefficients[:, :, 1:3]) -
                                      np.exp(-nominal[0] * ANGLE_STEP / nominal[2] * 12)))
    z, w = perturbation.T
    weights = np.column_stack((z, w, z*z/2, z*w, w*w/2))
    linear = coefficients[:, :, 0] + np.einsum("nik,nk->ni", coefficients[:, :, 1:3], weights[:, :2])
    quadratic = coefficients[:, :, 0] + np.einsum("nik,nk->ni", coefficients[:, :, 1:], weights)
    linear_error = np.max(np.abs(linear - shifted))
    quadratic_error = np.max(np.abs(quadratic - shifted))
    if determinant_error > 1e-7 or quadratic_error > linear_error / 50:
        raise ValueError("Variational determinant or Taylor remainder check failed")
    return {"liouville_determinant_error": float(determinant_error),
            "linear_taylor_error": float(linear_error), "quadratic_taylor_error": float(quadratic_error),
            "nominal_rk4_parity": True, "chebyshev_polynomial_derivative_check": True}
