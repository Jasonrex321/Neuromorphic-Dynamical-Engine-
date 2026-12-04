"""Separate Duffing controls, measurement stresses and a coupled-system probe."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtri
from scipy.stats import qmc

from adaptation_study import model as M
from exploration_study import fast

F = M.previous
BASE = M.BASE
MONITOR = BASE.MONITOR
PHASE = np.arange(BASE.TICKS) * fast.ANGLE
FREQ_FLIP = 1.2831003397614889
FLIP_STATE = np.array([-1.2311428723951432, 0.4763245936920761])
BANK = np.geomspace(0.12, 0.31, 9)
NODES = ndtri(qmc.Sobol(3, scramble=True, seed=M.NODE_SEED).random_base2(7))
NODES[:64] = M.NODES
ARMS_PHYSICS = ("fixed", "adaptive", "bank", "current_damping_oracle")
SHIFTS = (
    "ordinary",
    "noise20",
    "gap",
    "irregular",
    "flip_cross",
    "flip_sham",
    "coupled",
)


def layout():
    normal = [(0.258, 1.132), (0.294, 1.238), (0.328, 1.285), (0.343, 1.116)]
    confirm = [(0.249, 1.162), (0.278, 1.31), (0.308, 1.088), (0.351, 1.257)]
    upstream = M.design(False)
    result = {k: upstream[k] for k in ("train", "select", "calibration")}
    for ix, (split, pairs) in enumerate(
        (("development", normal), ("confirmation", confirm))
    ):
        rows = []
        for j, (drive, freq) in enumerate(pairs):
            for k, family in enumerate(M.FAMILIES):
                sign = (-1) ** (j + k + ix)
                gamma = 0.20 + sign * 0.026
                rows.append(
                    {
                        "drive": drive,
                        "frequency": freq,
                        "family": family,
                        "count": 18,
                        "seed": 647000 + ix * 100 + j * 3 + k,
                        "group": j,
                        "gamma_start": gamma,
                        "gamma_end": gamma
                        - sign * (0.066 if family != "constant" else 0.0),
                        "jump_tick": 71 + (j % 3) * 6,
                    }
                )
        result[split] = rows
    ramps = {"flip_cross": [], "flip_sham": []}
    for j, (sign, span) in enumerate(
        ((1, 0.008), (-1, 0.008), (1, 0.016), (-1, 0.016))
    ):
        for i, key in enumerate(ramps):
            ramps[key].append(
                {
                    "drive": 0.26,
                    "frequency": FREQ_FLIP,
                    "family": "constant",
                    "count": 24,
                    "seed": 648000 + j,
                    "group": j,
                    "gamma_start": 0.20,
                    "gamma_end": 0.20,
                    "jump_tick": 80,
                    "ramp_start": FREQ_FLIP - sign * span + i * 2 * span,
                    "ramp_end": FREQ_FLIP + sign * span + i * 2 * span,
                }
            )
    return result | ramps


def reference_extra(row, initial, phase_lag, tolerance, coupled):
    angular_frequency = row["frequency"]
    omega0 = row.get("ramp_start", angular_frequency)
    omega1 = row.get("ramp_end", angular_frequency)
    amplitude = row["drive"]
    gamma0, gamma1 = row["gamma_start"], row["gamma_end"]
    family = row["family"]
    n = len(initial)
    dimensions = 4 if coupled else 2
    state = np.empty((n, BASE.TICKS, 2))
    past_x = np.empty((n, BASE.TICKS))
    phases = PHASE[None, :] - phase_lag * fast.ANGLE
    for i in range(0, n, 8):
        group = initial[i : i + 8]

        def solve(vector, left, right, fixed):
            def rhs(theta, vec):
                x, v = vec.reshape(-1, dimensions).T[:2]
                omega = omega0 + (omega1 - omega0) * theta / PHASE[-1]
                gamma = (
                    gamma0 + (gamma1 - gamma0) * theta / PHASE[-1]
                    if family == "drift"
                    else fixed
                )
                acceleration = (
                    x - x * x * x - gamma * v + amplitude * np.cos(group[:, 2] + theta)
                )
                values = (v, acceleration)
                if coupled:
                    y, u = vec.reshape(-1, dimensions).T[2:]
                    values = (
                        v,
                        acceleration + 0.055 * (y - x),
                        u,
                        0.72 * y
                        - 0.9 * y * y * y
                        - 0.17 * u
                        + 0.12 * np.cos(group[:, 2] + theta + 0.40)
                        + 0.055 * (x - y),
                    )
                return np.column_stack(values).ravel() / omega

            sol = solve_ivp(
                rhs,
                (left, right),
                vector,
                rtol=tolerance[0],
                atol=tolerance[1],
                method="DOP853",
                dense_output=True,
            )
            assert sol.success and sol.t[-1] == right
            return sol.sol

        start = group[:, :2]
        if coupled:
            start = np.column_stack((start, group[:, 3:]))
        jump = PHASE[row["jump_tick"]]
        if family == "jump":
            left = solve(start.ravel(), 0.0, jump, gamma0)
            right = solve(left(jump), jump, PHASE[-1], gamma1)

            def sample(q):
                return np.where(
                    q[None, :] < jump,
                    left(np.minimum(q, jump)),
                    right(np.maximum(q, jump)),
                )
        else:
            sample = solve(start.ravel(), 0.0, PHASE[-1], gamma0)
        state[i : i + len(group)] = (
            sample(PHASE)
            .T.reshape(BASE.TICKS, len(group), dimensions)[:, :, :2]
            .transpose(1, 0, 2)
        )
        for j in range(len(group)):
            past_x[i + j] = sample(phases[i + j]).T.reshape(
                BASE.TICKS, len(group), dimensions
            )[:, j, 0]
    freq = np.linspace(omega0, omega1, BASE.TICKS)
    actual = (
        np.linspace(gamma0, gamma1, BASE.TICKS)
        if family == "drift"
        else np.full(BASE.TICKS, gamma0)
    )
    if family == "jump":
        actual[row["jump_tick"] :] = gamma1
    assert np.isfinite(state).all() and np.isfinite(past_x).all()
    return state, past_x, freq, actual


def raw(row, scenario, verify=True):
    rng = np.random.default_rng(row["seed"])
    n = row["count"]
    initial = rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], (n, 3))
    noise = rng.normal(size=(n, BASE.TICKS))
    gap = rng.random((n, BASE.TICKS))
    lag = rng.uniform(0, 0.42, (n, BASE.TICKS))
    lag[:, 0] = 0.0
    mask = np.ones(noise.shape, dtype=bool)
    if scenario == "gap":
        mask = gap > 0.12
        mask[:, 0] = True
    if scenario not in {"irregular"}:
        lag[:] = 0.0
    if scenario.startswith("flip"):
        count = n // 2
        side = (-1.0) ** np.arange(count)
        initial[:count, :2] = side[:, None] * (
            FLIP_STATE + rng.normal(0.0, [0.06, 0.10], (count, 2))
        )
        initial[:count, 2] = np.where(side == 1, 0.0, np.pi)
    if scenario == "coupled":
        initial = np.column_stack(
            (initial, rng.uniform([-1.15, -0.65], [1.15, 0.65], (n, 2)))
        )
    tol1, tol2 = (2e-12, 2e-14), (2e-13, 2e-15)
    if scenario in {"irregular", "coupled"} or scenario.startswith("flip"):
        state, measurement, freq, gamma = reference_extra(
            row, initial, lag, tol2, scenario == "coupled"
        )
        other = (
            reference_extra(row, initial, lag, tol1, scenario == "coupled")[0]
            if verify
            else state
        )
    else:
        state, gamma = M.truth(row, initial, tol2)
        other = M.truth(row, initial, tol1)[0] if verify else state
        measurement = state[..., 0]
        freq = np.full(BASE.TICKS, row["frequency"])
    np.testing.assert_array_equal(
        BASE.well_history(state[..., 0]), BASE.well_history(other[..., 0])
    )
    peak = float(np.max(np.abs(state - other)))
    return initial, state, measurement, noise, mask, freq, gamma, peak


def posterior(windows, phase, drive, freq, sd, norm, q, logs=None, mask=None):
    fixed = logs is not None
    starts = np.full(len(windows), fast.LOG_NOMINAL) if logs is None else logs
    available = np.ones(windows.shape, dtype=bool) if mask is None else mask
    return fast.posterior(
        windows,
        phase,
        drive,
        freq,
        sd,
        norm[2][0],
        norm[2][1],
        starts,
        0.0 if fixed else M.START_LOG_SD,
        0.0 if fixed else q,
        available,
    )


def bank_posterior(windows, phase, drive, freq, sd, norm, mask, nodes):
    means, covs, log_weights = [], [], []
    for g in BANK:
        log = np.log(g)
        mean, cov, likelihood = posterior(
            windows, phase, drive, freq, sd, norm, 0.0, np.full(len(windows), log), mask
        )
        means.append(mean)
        covs.append(cov)
        log_weights.append(
            likelihood - 0.5 * ((log - fast.LOG_NOMINAL) / M.START_LOG_SD) ** 2
        )
    mean = np.stack(means, axis=1)
    cov = np.stack(covs, axis=1)
    weights = np.stack(log_weights, axis=1)
    weights = np.exp(weights - weights.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    cumulative = np.cumsum(weights, axis=1)
    # A stratified, deterministic allocation preserves the total of 64 states.
    choice = np.minimum(
        (
            cumulative[:, :, None]
            < ((np.arange(len(nodes)) + 0.5) / len(nodes))[None, None, :]
        ).sum(1),
        len(BANK) - 1,
    )
    rows = np.arange(len(windows))[:, None]
    point = mean[rows, choice].copy()
    factors = np.linalg.cholesky(cov[:, :, :2, :2] + 1e-10 * np.eye(2))
    point[:, :, :2] += np.einsum("npij,pj->npi", factors[rows, choice], nodes[:, :2])
    return point, weights @ BANK


def history_arrays(obs, phase, freq, drive, center, scale, length):
    total = obs.shape[1]
    seen = np.isfinite(obs)
    recent = np.maximum.accumulate(np.where(seen, np.arange(total), -1), axis=1)
    values = np.take_along_axis(np.nan_to_num(obs), np.maximum(recent, 0), axis=1)
    position = np.where(recent >= 0, (values - center) / scale, 0.0)
    well = BASE.well_history(obs)
    signal = np.stack(
        (
            position,
            np.cos(phase),
            np.sin(phase),
            seen,
            well,
            np.full_like(obs, (drive - 0.30) / 0.05),
            np.broadcast_to((freq - 1.20) / 0.12, obs.shape),
        ),
        axis=-1,
    )
    padded = np.pad(signal, ((0, 0), (length - 1, 0), (0, 0)))
    return padded[:, MONITOR[:, None] + np.arange(length)], well[:, MONITOR]


def features(row, data, norm, q, scenario, controls=True, profile=False):
    initial, state, signal, noise, seen, freq, gamma, peak = data
    sd = (0.20 if scenario == "noise20" else 0.10) * norm[1]
    obs = np.where(seen, signal + sd * noise, np.nan)
    phase = initial[:, 2, None] + PHASE
    sequences, well = history_arrays(obs, phase, freq, row["drive"], *norm[:2], 64)
    present = np.isfinite(obs[:, M.HISTORY])
    valid = (well != 0) & present[:, :, -1] & (present.sum(2) >= 8)
    rows, col = np.nonzero(valid)
    ticks = MONITOR[col]
    theta = phase[rows, ticks]
    w = well[valid]
    x = np.nan_to_num(obs[:, M.HISTORY][valid])
    args = (x, theta, row["drive"], freq[ticks], sd, norm, q)
    mean, cov, _ = posterior(*args, mask=present[valid])
    states = fast.draw(mean, cov, NODES[:64])
    onset = fast.propagate(states, theta, row["drive"], freq[ticks], w, 4, True)
    p = fast.bins(onset)
    center = (
        fast.central(mean, theta, row["drive"], freq[ticks]) * (-w[:, None]) / norm[1]
    )
    physics = np.column_stack(
        (p, center, mean[:, 2] - fast.LOG_NOMINAL, np.sqrt(cov[:, 2, 2]))
    ).astype("f4")
    forecasts = {"adaptive": p[:, 3:16].sum(1)}
    diagnostic = {"gamma_adaptive": np.exp(mean[:, 2]), "gamma_actual": gamma[ticks]}
    if controls:
        for arm, logs in (
            ("fixed", np.full(len(x), fast.LOG_NOMINAL)),
            ("current_damping_oracle", np.log(gamma[ticks])),
        ):
            m, c, _ = posterior(*args, logs=logs, mask=present[valid])
            sample = fast.draw(m, c, NODES[:64], fixed=True)
            event = fast.propagate(sample, theta, row["drive"], freq[ticks], w, 4, True)
            forecasts[arm] = (event >= 4).mean(1)
        sample, expected = bank_posterior(
            x, theta, row["drive"], freq[ticks], sd, norm, present[valid], NODES[:64]
        )
        entry = fast.propagate(sample, theta, row["drive"], freq[ticks], w, 4, True)
        forecasts["bank"] = (entry >= 4).mean(1)
        diagnostic["gamma_bank"] = expected
    cores = BASE.well_history(state[..., 0])
    switch = np.pad(
        np.where(
            (cores[:, 1:] != cores[:, :-1]) & (cores[:, :-1] != 0), cores[:, 1:], 0
        ),
        ((0, 0), (1, 0)),
    )
    result = {"well": well, "available": valid, "switch": switch}
    result["leads"], result["labels"] = F.study.study.timing.timing_labels(result)
    result.update(
        physics=physics,
        history=sequences[valid].astype("f4"),
        forecasts=forecasts,
        numerical_peak=peak,
        diagnostic=diagnostic,
    )
    if profile:
        index = np.arange(0, len(w), max(1, len(w) // 64))[:64]
        result["profile"] = {
            "mean": mean[index],
            "cov": cov[index],
            "states": states[index],
            "phase": theta[index],
            "drive": row["drive"],
            "frequency": freq[ticks][index],
            "well": w[index],
            "window": x[index],
            "sd": sd,
            "mask": present[valid][index],
        }
    return result
