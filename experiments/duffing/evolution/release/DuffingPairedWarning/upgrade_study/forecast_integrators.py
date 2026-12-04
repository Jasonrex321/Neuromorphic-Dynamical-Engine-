"""! @file
@brief Fixed-grid structure-of-arrays integrators for Duffing uncertainty forecasts.

See Hairer, Nørsett and Wanner, Solving Ordinary Differential Equations I,
Chapter III, and Desjardins and Vaillancourt, MAT 2384, Section 10.8.3.
"""

import operator

import numpy as np
from numba import njit

import experiment as base
import physics_timing_warning as physics
import transition_features as dynamics

METHODS = ("rk4", "abm4", "abm4_extrapolated")
MILNE = 19.0 / 270.0


@njit(inline="always")
def acceleration(x, v, damping, force):
    """! @brief Evaluate the normalized Duffing acceleration."""
    return x - x * x * x - damping * v + force


@njit(inline="always")
def rk4_step(x, v, h, damping, force_mid, force_end, a):
    """! @brief Advance one classical RK4 step given the initial acceleration.

    @param x Position at the beginning of the step.
    @param v Velocity at the beginning of the step.
    @param h Step duration in oscillator time.
    @param damping Coefficient of the linear velocity term.
    @param force_mid Drive at the midpoint shared by stages two and three.
    @param force_end Drive at the end of the step.
    @param a Acceleration at the beginning of the step.
    @return Accepted position and velocity.
    """
    half = h / 2.0
    v_mid = v + half * a
    b = acceleration(x + half * v, v_mid, damping, force_mid)
    v_mid2 = v + half * b
    c = acceleration(x + half * v_mid, v_mid2, damping, force_mid)
    v_end = v + h * c
    d = acceleration(x + h * v_mid2, v_end, damping, force_end)
    return (
        x + h / 6.0 * (v + 2.0 * v_mid + 2.0 * v_mid2 + v_end),
        v + h / 6.0 * (a + 2.0 * b + 2.0 * c + d),
    )


@njit(inline="always")
def predict(y, f0, f1, f2, f3, h24):
    """! @brief Predict one state component from four equally spaced derivatives.

    @return Predicted state and the unscaled Adams–Bashforth increment.
    """
    increment = 55.0 * f0 - 59.0 * f1 + 37.0 * f2 - 9.0 * f3
    return y + h24 * increment, increment


@njit(inline="always")
def correct(y, f_predicted, f0, f1, f2, predicted_increment, h24, extrapolate):
    """! @brief Apply one Adams–Moulton correction with optional Milne extrapolation."""
    increment = 9.0 * f_predicted + 19.0 * f0 - 5.0 * f1 + f2
    if extrapolate:
        # Apply the Milne correction to the increment to preserve small differences.
        increment -= MILNE * (increment - predicted_increment)
    return y + h24 * increment


@njit(cache=True, fastmath={"contract"})
def _integrate(initial, phase, damping, drive, frequency, substeps, ticks, method):
    """! @brief Advance the ensemble in a single native loop.

    @details Each origin has one drive phase. All members for one state
    component are contiguous. The Adams history indexes derivatives by step
    modulo four and persists across sensor-tick boundaries.
    """
    _, origins, members = initial.shape
    result = np.empty((ticks + 1, 2, origins, members))
    result[0] = initial
    state = np.empty((2, members))
    # Each state component and history slot is contiguous across ensemble members.
    slope = np.empty((4, 2, members))
    delta = dynamics.ANGLE_STEP / substeps
    h = delta / frequency
    h24 = h / 24.0
    for origin in range(origins):
        state[:] = initial[:, origin]
        start = phase[origin]
        force = drive * np.cos(start)
        for step in range(ticks * substeps):
            slot = step & 3
            next_slot = (step + 1) & 3
            force_end = drive * np.cos(start + (step + 1) * delta)
            if method == 0 or step < 3:
                force_mid = drive * np.cos(start + (step + 0.5) * delta)
                for member in range(members):
                    x, v = state[0, member], state[1, member]
                    a = acceleration(x, v, damping, force)
                    if method != 0:
                        slope[slot, 0, member] = v
                        slope[slot, 1, member] = a
                    x, v = rk4_step(x, v, h, damping, force_mid, force_end, a)
                    state[0, member], state[1, member] = x, v
            else:
                previous_slot = (step - 1) & 3
                older_slot = (step - 2) & 3
                if step == 3:
                    for member in range(members):
                        slope[slot, 0, member] = state[1, member]
                        slope[slot, 1, member] = acceleration(
                            state[0, member], state[1, member], damping, force
                        )
                for member in range(members):
                    x, v = state[0, member], state[1, member]
                    dx0 = slope[slot, 0, member]
                    dx1 = slope[previous_slot, 0, member]
                    dx2 = slope[older_slot, 0, member]
                    dv0 = slope[slot, 1, member]
                    dv1 = slope[previous_slot, 1, member]
                    dv2 = slope[older_slot, 1, member]
                    xp, px = predict(x, dx0, dx1, dx2, slope[next_slot, 0, member], h24)
                    vp, pv = predict(v, dv0, dv1, dv2, slope[next_slot, 1, member], h24)
                    ap = acceleration(xp, vp, damping, force_end)
                    x = correct(x, vp, dx0, dx1, dx2, px, h24, method == 2)
                    v = correct(v, ap, dv0, dv1, dv2, pv, h24, method == 2)
                    state[0, member], state[1, member] = x, v
                    slope[next_slot, 0, member] = v
                    slope[next_slot, 1, member] = acceleration(x, v, damping, force_end)
            if (step + 1) % substeps == 0:
                result[(step + 1) // substeps, :, origin] = state
            force = force_end
    return result


def integrate(initial, phase, config, *, method="rk4", substeps=4, ticks=base.LEAD_MAX):
    """! @brief Advance a batch of Duffing states on a sensor-aligned fixed grid.

    @param initial Float64-compatible array with axes (state component, origin, ensemble member).
    @param phase Initial drive phase in radians, one value per origin.
    @param config Damping, drive amplitude and positive drive angular frequency.
    @param method Integrator name. Classical RK4 is the runtime default.
    @param substeps Equal internal steps per sensor tick.
    @param ticks Number of future sensor ticks to save.
    @return Array (ticks + 1, 2, origins, members), including the input at tick zero.
    @exception ValueError A shape, method, step count or physical parameter is invalid.
    @note Each invocation initializes a new trajectory. For Adams, the first
    three internal steps seed the history with RK4.
    """
    initial = np.ascontiguousarray(initial, dtype=np.float64)
    phase = np.ascontiguousarray(phase, dtype=np.float64)
    damping, drive, frequency = map(float, config)
    substeps, ticks = operator.index(substeps), operator.index(ticks)
    if initial.ndim != 3 or initial.shape[0] != 2 or phase.shape != (initial.shape[1],):
        raise ValueError("Expected states (2, origin, member) and one phase per origin")
    if substeps < 1 or ticks < 0:
        raise ValueError("Expected at least one substep and a nonnegative tick count")
    if not np.isfinite((damping, drive, frequency)).all() or frequency <= 0:
        raise ValueError("Expected finite parameters and a strictly positive frequency")
    if not np.isfinite(initial).all() or not np.isfinite(phase).all():
        raise ValueError("Expected finite initial states and phases")
    return _integrate(initial, phase, damping, drive, frequency, substeps, ticks, METHODS.index(method))


def ensemble(mean, covariance, nodes, chebyshev):
    """! @brief Pack central and uncertainty paths into contiguous component arrays.

    @return Packed states and initial positions at the probability-sampling nodes.
    """
    factor = np.linalg.cholesky(covariance + 1e-10 * np.eye(2))
    particles = mean[:, :, None] + factor @ nodes.T
    if chebyshev:
        members = mean[:, :, None] + factor @ dynamics.COLLOCATION.T
    else:
        members = particles
    initial = np.concatenate((mean[:, :, None], members), axis=2)
    return np.ascontiguousarray(initial.transpose(1, 0, 2)), particles[:, 0]


def forecast_positions(trajectory, nodes, chebyshev):
    """! @brief Extract central and sampled forecast positions from a saved rollout.

    @details In Chebyshev mode the original five derivative functionals project
    the 16 collocation positions onto linear and quadratic terms at the center.
    """
    central = trajectory[1:, 0, :, 0].T
    members = trajectory[1:, 0, :, 1:]
    if chebyshev:
        x, y = nodes.T
        terms = np.stack((x, y, x * x / 2, x * y, y * y / 2))
        members = trajectory[1:, 0, :, :1] + (members @ dynamics.FUNCTIONALS) @ terms
    return central, members


def first_entries(positions, initial_positions, well):
    """! @brief Track the first sampled entry into each origin's opposing well.

    @return One-based lead tick per member, with zero for no entry.
    """
    last = physics.visit(initial_positions, well[:, None])
    first = np.zeros(last.shape, dtype=np.intp)
    target = -well[:, None]
    for tick, position in enumerate(positions, 1):
        last, first = physics.record_entry(position, last, first, target, tick)
    return first


@njit(cache=True)
def _entry_histogram(positions, initial_positions, well):
    """! @brief Count one first-entry outcome per member in a single native pass."""
    ticks, origins, members = positions.shape
    bins = np.zeros((origins, ticks + 1), dtype=np.float64)
    for origin in range(origins):
        target = -well[origin]
        for member in range(members):
            x = initial_positions[origin, member]
            last = 1 if x >= base.CORE else -1 if x <= -base.CORE else well[origin]
            entry = ticks
            for tick in range(ticks):
                x = positions[tick, origin, member]
                current = 1 if x >= base.CORE else -1 if x <= -base.CORE else last
                if current == target and current != last:
                    entry = tick
                    break
                last = current
            bins[origin, entry] += 1
    return bins / members


def forecast(mean, covariance, phase, well, config, nodes=dynamics.PARTICLES,
             *, method="rk4", substeps=4, chebyshev=True):
    """! @brief Forecast central positions and sampled well-entry probabilities.

    @param mean Estimated position and velocity, shape (origins, 2).
    @param covariance Symmetric estimated state covariance, shape (origins, 2, 2).
    @param phase Current drive phase in radians, shape (origins,).
    @param well Current well sign, -1 or +1, for each origin.
    @param config Damping, drive amplitude and angular frequency.
    @param nodes Nonempty standardized sampling points, shape (members, 2).
    @param method Propagator name. Classical RK4 is the default.
    @param substeps Number of fixed steps per sensor tick.
    @param chebyshev Derive a quadratic map from collocation paths when true.
    @return Central paths (origins, 16) and histogram (origins, 17). Column 16
    holds the fraction without a sampled opposite-well entry.
    @exception ValueError Invalid inputs or a nonfinite rollout.
    @exception numpy.linalg.LinAlgError Covariance remains indefinite after diagonal regularization.
    """
    mean = np.asarray(mean, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)
    nodes = np.asarray(nodes, dtype=np.float64)
    well = np.asarray(well)
    if mean.ndim != 2 or mean.shape[1] != 2:
        raise ValueError("Expected mean with shape (origins, 2)")
    if covariance.shape != (len(mean), 2, 2) or well.shape != (len(mean),):
        raise ValueError("Expected one covariance and well sign per origin")
    if nodes.ndim != 2 or nodes.shape[1] != 2 or len(nodes) == 0:
        raise ValueError("Expected nonempty sampling nodes with shape (members, 2)")
    if not np.isin(well, (-1, 1)).all() or not np.isfinite(nodes).all():
        raise ValueError("Expected well signs -1 or +1 and finite sampling nodes")
    if not np.isfinite(covariance).all() or not np.allclose(
        covariance[:, 0, 1], covariance[:, 1, 0], rtol=1e-12, atol=1e-14
    ):
        raise ValueError("Expected finite symmetric covariances")
    initial, initial_positions = ensemble(mean, covariance, nodes, chebyshev)
    trajectory = integrate(initial, phase, config, method=method, substeps=substeps)
    if not np.isfinite(trajectory).all():
        raise ValueError(f"Nonfinite rollout using {method} with {substeps} substeps")
    central, positions = forecast_positions(trajectory, nodes, chebyshev)
    if not np.isfinite(positions).all():
        raise ValueError(f"Nonfinite forecast using {method} with {substeps} substeps")
    return central, _entry_histogram(positions, initial_positions, well.astype(np.intp))
