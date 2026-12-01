"""Causal observations, truth schedules, and estimators for the damping study."""

from itertools import product

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtri
from scipy.stats import qmc

from upgrade_study import features as previous

BASE = previous.base
DYNAMICS = previous.D
PHYSICS = previous.PHYSICS
HISTORY = previous.HISTORY
MONITOR = BASE.MONITOR
NOMINAL = 0.20
BOUNDS = np.log([0.08, 0.40])
START_LOG_SD = 0.20
Q_CANDIDATES = (0.0, 0.006, 0.015, 0.035, 0.07)
NODE_SEED = 641329
NODES = ndtri(qmc.Sobol(3, scramble=True, seed=NODE_SEED).random_base2(6))
FAMILIES = ("constant", "drift", "jump")
ARM_KEYS = ("fixed", "adaptive", "feedforward", "recurrent")
DESIGNS = {
    "train": [(a, w) for a, w in product((0.252, 0.302, 0.346), (1.087, 1.204, 1.313))],
    "select": [(0.268, 1.151), (0.325, 1.255), (0.288, 1.29)],
    "calibration": [(0.273, 1.27), (0.323, 1.13), (0.31, 1.23), (0.282, 1.19)],
    "test": [
        (0.264, 1.158),
        (0.336, 1.218),
        (0.285, 1.245),
        (0.318, 1.102),
        (0.244, 1.281),
        (0.345, 1.331),
    ],
}
SIZES = {"train": 10, "select": 13, "calibration": 12, "test": 24}


def design(smoke):
    out = {}
    for split_i, (split, pairs) in enumerate(DESIGNS.items()):
        out[split] = []
        for group_i, (drive, frequency) in enumerate(pairs[:2] if smoke else pairs):
            for kind_i, family in enumerate(FAMILIES):
                sign = (-1) ** (group_i + kind_i + split_i)
                start = NOMINAL + sign * (0.023 if split == "test" else 0.016)
                end = start
                if family != "constant":
                    change = 0.052 if family == "jump" else 0.06
                    if split == "test":
                        change *= 1.18
                    end -= sign * change
                out[split].append(
                    {
                        "family": family,
                        "group": group_i,
                        "drive": drive,
                        "frequency": frequency,
                        "gamma_start": start,
                        "gamma_end": end,
                        "jump_tick": 66
                        + 4 * (group_i % 4)
                        + (7 if split == "test" else 0),
                        "count": 3 if smoke else SIZES[split],
                        "seed": (642000 if smoke else 641000)
                        + split_i * 100
                        + group_i * 3
                        + kind_i,
                    }
                )
    seen = [(a, w) for pairs in DESIGNS.values() for a, w in pairs]
    assert len(seen) == len(set(seen))
    assert len({r["seed"] for rows in out.values() for r in rows}) == sum(
        map(len, out.values())
    )
    return out


def truth(row, initial, tolerance):
    """Reference with exact restart at the damping jump."""
    drive, frequency = row["drive"], row["frequency"]
    family = row["family"]
    gamma0, gamma1 = row["gamma_start"], row["gamma_end"]
    times = np.arange(BASE.TICKS) * DYNAMICS.ANGLE_STEP / frequency
    jump = row["jump_tick"]
    schedule = (
        np.linspace(gamma0, gamma1, BASE.TICKS)
        if family == "drift"
        else np.full(BASE.TICKS, gamma0)
    )
    if family == "jump":
        schedule[jump:] = gamma1
    result = np.empty((len(initial), BASE.TICKS, 2))
    for start in range(0, len(initial), 8):
        group = initial[start : start + 8]

        def integrate(first, time, gamma, time_drift):
            def rhs(t, s):
                x, v = s.reshape(-1, 2).T
                damping = (
                    gamma0 + (gamma1 - gamma0) * t / times[-1] if time_drift else gamma
                )
                a = x - x**3 - damping * v + drive * np.cos(group[:, 2] + frequency * t)
                return np.column_stack((v, a)).ravel()

            sol = solve_ivp(
                rhs,
                (time[0], time[-1]),
                first,
                t_eval=time,
                method="DOP853",
                rtol=tolerance[0],
                atol=tolerance[1],
            )
            if (
                not sol.success
                or not np.array_equal(sol.t, time)
                or not np.isfinite(sol.y).all()
            ):
                raise ValueError(sol.message)
            return sol.y

        if family == "jump":
            left = integrate(group[:, :2].ravel(), times[: jump + 1], gamma0, False)
            right = integrate(left[:, -1], times[jump:], gamma1, False)
            path = np.column_stack((left, right[:, 1:]))
        else:
            path = integrate(group[:, :2].ravel(), times, gamma0, family == "drift")
        result[start : start + len(group)] = path.T.reshape(
            BASE.TICKS, len(group), 2
        ).transpose(1, 0, 2)
    return result, schedule


def generate(row, verify=False):
    rng = np.random.default_rng(row["seed"])
    initial = rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], (row["count"], 3))
    noise = rng.normal(size=(len(initial), BASE.TICKS))
    fine, gamma = truth(row, initial, (2e-13, 2e-15))
    check = None
    if verify:
        coarse, _ = truth(row, initial, (2e-12, 2e-14))
        cores = [BASE.well_history(x[..., 0]) for x in (coarse, fine)]
        if np.any(cores[0] != cores[1]):
            tighter, _ = truth(row, initial, (2e-14, 2e-16))
            np.testing.assert_array_equal(cores[1], BASE.well_history(tighter[..., 0]))
        check = {
            "peak_state_difference": float(np.max(np.abs(coarse - fine))),
            "coarse_core_disagreements": int(np.sum(cores[0] != cores[1])),
        }
    return initial, noise, fine, gamma, check


def advance(s, phase, drive, frequency, derivatives=False):
    """One observation interval, with optional Jacobian in log-damping coordinates."""
    delta = DYNAMICS.ANGLE_STEP / 4
    dt = delta / frequency

    def field(z, force):
        if not derivatives:
            x, v, log_gamma = np.moveaxis(z, -1, 0)
            return np.stack(
                (v, x - x**3 - np.exp(log_gamma) * v + force, np.zeros_like(x)), axis=-1
            )
        x, v, log_gamma = np.moveaxis(z[:, :, 0], -1, 0)
        gamma = np.exp(log_gamma)
        jac = z[:, :, 1:]
        out = np.zeros_like(z)
        out[:, 0, 0] = v
        out[:, 1, 0] = x - x**3 - gamma * v + force
        out[:, 0, 1:] = jac[:, 1, :]
        out[:, 1, 1:] = (
            (1 - 3 * x * x)[:, None] * jac[:, 0, :]
            - gamma[:, None] * jac[:, 1, :]
            - (gamma * v)[:, None] * jac[:, 2, :]
        )
        return out

    for i in range(4):
        angle = phase + i * delta
        f0, fm, f1 = [drive * np.cos(angle + offset * delta) for offset in (0, 0.5, 1)]
        a = field(s, f0)
        b = field(s + 0.5 * dt * a, fm)
        c = field(s + 0.5 * dt * b, fm)
        d = field(s + dt * c, f1)
        s = s + dt / 6 * (a + 2 * b + 2 * c + d)
    return s


def posterior(windows, phase, drive, frequency, sd, prior, q):
    mean = np.broadcast_to(np.r_[prior[0], np.log(NOMINAL)], (len(windows), 3)).copy()
    cov = np.zeros((len(windows), 3, 3))
    cov[:, :2, :2] = prior[1]
    cov[:, 2, 2] = START_LOG_SD**2
    eye = np.broadcast_to(np.eye(3), cov.shape)
    for j in range(windows.shape[1]):
        offset = j - windows.shape[1] + 1
        gain = cov[:, :, 0] / (cov[:, 0, 0] + sd**2)[:, None]
        mean += gain * (windows[:, j] - mean[:, 0])[:, None]
        mean[:, 2] = np.clip(mean[:, 2], *BOUNDS)
        residual = eye.copy()
        residual[:, :, 0] -= gain
        cov = (
            residual @ cov @ residual.transpose(0, 2, 1)
            + sd**2 * gain[:, :, None] * gain[:, None, :]
        )
        if offset:
            packed = np.concatenate((mean[:, :, None], eye), axis=2)
            stepped = advance(
                packed, phase + offset * DYNAMICS.ANGLE_STEP, drive, frequency, True
            )
            mean, jac = stepped[:, :, 0], stepped[:, :, 1:]
            cov = jac @ cov @ jac.transpose(0, 2, 1)
            cov[:, 2, 2] += q * q
    return mean, (cov + cov.transpose(0, 2, 1)) / 2


def forecast(
    mean, cov, phase, well, drive, frequency, adaptive, central=True, fused=True
):
    """Forecast the same 64 candidate paths across both physics alternatives."""
    factor = np.linalg.cholesky(cov + np.eye(mean.shape[-1]) * 1e-10)
    state = mean[:, None, :] + NODES[:, : mean.shape[-1]] @ factor.transpose(0, 2, 1)
    if not adaptive:
        state = np.concatenate(
            (state, np.full(state.shape[:-1] + (1,), np.log(NOMINAL))), axis=-1
        )
        mean = np.column_stack((mean, np.full(len(mean), np.log(NOMINAL))))
    state[:, :, 2] = np.clip(state[:, :, 2], *BOUNDS)
    last = PHYSICS.visit(state[:, :, 0], well[:, None])
    first = np.zeros(last.shape, dtype=np.int8)
    target = -well[:, None]
    if central and fused:
        state = np.concatenate((state, mean[:, None, :]), axis=1)
    center = []
    for j in previous.LEADS:
        angle = phase + (j - 1) * DYNAMICS.ANGLE_STEP
        state = advance(state, angle[:, None], drive, frequency)
        last, first = PHYSICS.record_entry(
            state[:, : len(NODES), 0], last, first, target, j
        )
        if central:
            if not fused:
                mean = advance(mean, angle, drive, frequency)
            center.append(state[:, -1, 0] if fused else mean[:, 0])
    bins = previous.histogram(first)
    return bins, np.column_stack(center) if central else None


def observations(row, raw, mean, scale):
    initial, noise, state, gamma, check = raw
    clean = state[..., 0]
    observed = clean + 0.10 * scale * noise
    history, well, valid, phase = previous.study.observations(
        observed, initial[:, 2], mean, scale
    )
    conf = np.array([(row["drive"] - 0.30) / 0.05, (row["frequency"] - 1.20) / 0.12])
    features = np.concatenate(
        (history, np.broadcast_to(conf, (*history.shape[:-1], 2))), axis=-1
    )
    cores = BASE.well_history(clean)
    switches = np.where(
        (cores[:, 1:] != cores[:, :-1]) & (cores[:, :-1] != 0), cores[:, 1:], 0
    )
    record = {
        "well": well,
        "available": valid,
        "switch": np.pad(switches, ((0, 0), (1, 0))),
    }
    leads, labels = previous.study.study.timing.timing_labels(record)
    return (
        record
        | {
            "history": features[valid].astype(np.float32),
            "leads": leads,
            "labels": labels,
            "windows": observed[:, HISTORY][valid],
            "phase": phase[valid],
            "observed": observed,
            "check": check,
        },
        gamma,
        state,
    )
