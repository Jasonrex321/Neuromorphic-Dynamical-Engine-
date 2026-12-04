"""Data, uncertainty forecasts and scoring for the matched upgrade study."""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

import experiment as base
import transition_holdout as truth
import transition_study as study

D = study.dynamics
PHYSICS = study.study.physics
LEADS = base.FORECAST_OFFSETS
HISTORY = study.study.ANGLES
FULL = (np.arange(base.TICKS) - base.LEAD_MAX >= base.FIRST) & (
    np.arange(base.TICKS) - base.LEAD_MIN < base.STOP
)
NODES64 = PHYSICS.normal_nodes(6)
FOLD = 0.11769690830462985
FOLD_STATE = np.array([1.170983577269023, 0.2911053770522577])
ANCHORS = {
    "train": list(product((-0.9, 0.9), repeat=3))
    + [(0.1, -0.1, 0.15), (-0.65, 0.2, -0.5), (0.5, -0.4, 0.45)],
    "select": [(-0.65, -0.35, 0.30), (0.55, 0.4, -0.5), (0.05, 0.55, 0.1)],
    "calibrate": [
        (-0.6, 0.25, 0.55),
        (0.6, -0.25, -0.55),
        (-0.25, -0.65, -0.35),
        (0.35, 0.75, 0.2),
    ],
    "test": [
        (-0.70, -0.4, -0.35),
        (0.7, 0.55, 0.4),
        (-0.45, 0.7, -0.65),
        (0.55, -0.70, 0.70),
        (0.20, 0.20, -0.10),
        (1.30, 0.15, -0.1),
        (-0.2, -1.30, 0.2),
        (0.25, -0.2, 1.30),
    ],
}
SIZES = {"train": 16, "select": 24, "calibrate": 36, "test": 48}


def design(smoke):
    rows = {}
    seed_base = 626000 if not smoke else 627000
    for index, (split, points) in enumerate(ANCHORS.items()):
        rows[split] = [
            {
                "id": f"{split}_{i}",
                "config": (study.NOMINAL + study.SPREAD * np.array(p)).tolist(),
                "n": 4 if smoke else SIZES[split],
                "seed": seed_base + 100 * index + i,
            }
            for i, p in enumerate(points[:2] if smoke else points)
        ]
    rows["fold"] = [
        {
            "id": f"fold_{offset:+.4f}",
            "config": [0.2, FOLD + offset, 1.2],
            "n": 8 if smoke else 48,
            "seed": seed_base + 500 + i,
            "fold_sampling": True,
        }
        for i, offset in enumerate((-0.002, -0.0005, 0.0005, 0.002))
    ]
    assert len(
        {tuple(row["config"]) for all_rows in rows.values() for row in all_rows}
    ) == sum(map(len, rows.values()))
    return rows


def initials(row):
    rng = np.random.default_rng(row["seed"])
    n = row["n"]
    initial = rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], (n, 3))
    if row.get("fold_sampling"):
        count = n // 2
        sign = np.where(np.arange(count) % 2 == 0, 1.0, -1.0)
        initial[:count, :2] = sign[:, None] * (
            FOLD_STATE + rng.normal(0.0, [0.04, 0.06], (count, 2))
        )
        initial[:count, 2] = np.where(sign == 1, 0.0, np.pi)
    return initial, rng.normal(size=(n, base.TICKS))


def drift_truth(initial, config, rtol, atol):
    gamma, drive, omega = config
    times = np.arange(base.TICKS) * D.ANGLE_STEP / omega
    states = np.empty((len(initial), base.TICKS, 2))
    for start in range(0, len(initial), 8):
        rows = initial[start : start + 8]

        def field(t, flat):
            x, v = flat.reshape(-1, 2).T
            damping = gamma * (0.90 + 0.20 * t / times[-1])
            return np.column_stack(
                (
                    v,
                    x
                    - x * x * x
                    - damping * v
                    + drive * np.cos(rows[:, 2] + omega * t),
                )
            ).ravel()

        result = solve_ivp(
            field,
            (0.0, times[-1]),
            rows[:, :2].ravel(),
            t_eval=times,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        assert (
            result.success
            and np.array_equal(result.t, times)
            and np.isfinite(result.y).all()
        )
        states[start : start + len(rows)] = result.y.T.reshape(
            len(times), len(rows), 2
        ).transpose(1, 0, 2)
    return states


def generate(row, check=False, drift=False):
    initial, noise = initials(row)
    solver = drift_truth if drift else truth.integrate
    state = solver(initial, row["config"], *truth.TOLERANCES[-1])
    if not check:
        return initial, state, noise, {}
    coarse = solver(initial, row["config"], *truth.TOLERANCES[0])
    a, b = (base.well_history(s[..., 0]) for s in (coarse, state))
    if np.any(a != b):
        third = solver(initial, row["config"], 1e-13, 1e-15)
        np.testing.assert_array_equal(b, base.well_history(third[..., 0]))
    return (
        initial,
        state,
        noise,
        {
            "two_tolerance_state_max": float(np.max(np.abs(coarse - state))),
            "coarse_core_disagreements": int(np.sum(a != b)),
        },
    )


def update(mean, covariance, measurement, variance):
    gain = covariance[:, :, 0] / (covariance[:, 0, 0] + variance)[:, None]
    mean = mean + gain * (measurement - mean[:, 0])[:, None]
    correction = np.broadcast_to(np.eye(2), covariance.shape).copy()
    correction[:, :, 0] -= gain
    covariance = (
        correction @ covariance @ correction.transpose(0, 2, 1)
        + variance * gain[:, :, None] * gain[:, None, :]
    )
    return mean, covariance


def streaming(observed, initial_phase, config, sd, prior, weights=None):
    """Update once per reading. Fixed process noise is a prespecified pilot choice."""
    mean = np.broadcast_to(prior[0], (len(observed), 2)).copy()
    covariance = np.broadcast_to(prior[1], (len(observed), 2, 2)).copy()
    identity = np.broadcast_to(np.eye(2), covariance.shape)
    process = np.diag((np.array([0.15, 0.40]) * sd) ** 2)
    means, covs, mixture_weights = [], [], []
    for tick in range(base.STOP):
        measurement = observed[:, tick]
        if weights is not None:
            variance = covariance[:, 0, 0] + sd**2
            weights = weights - (
                0.5 * (np.log(variance) + (measurement - mean[:, 0]) ** 2 / variance)
            ).reshape(-1, 2)
            weights = weights - np.logaddexp(weights[:, 0], weights[:, 1])[:, None]
        mean, covariance = update(mean, covariance, measurement, sd**2)
        if tick >= base.FIRST:
            means.append(mean)
            covs.append((covariance + covariance.transpose(0, 2, 1)) / 2)
            if weights is not None:
                mixture_weights.append(np.exp(weights))
        if tick + 1 < base.STOP:
            packed = np.concatenate((mean[:, :, None], identity), axis=2)
            propagated = D.advance(
                packed, initial_phase + tick * D.ANGLE_STEP, config, 4, derivatives=True
            )
            mean, jacobian = propagated[:, :, 0], propagated[:, :, 1:]
            covariance = jacobian @ covariance @ jacobian.transpose(0, 2, 1) + process
    return (
        np.stack(means, axis=1),
        np.stack(covs, axis=1),
        np.stack(mixture_weights, axis=1) if weights is not None else None,
    )


def histogram(first):
    return np.column_stack([np.mean(first == j, axis=1) for j in (*LEADS, 0)])


def central_path(mean, phase, config):
    state = mean
    positions = []
    for j in LEADS:
        state = D.advance(state, phase + (j - 1) * D.ANGLE_STEP, config, 4)
        positions.append(state[:, 0])
    return np.column_stack(positions)


def first_entries(mean, cov, phase, well, config, nodes, central=None):
    """Return a sampled first-entry histogram using direct paths or Chebyshev curvature."""
    factor = np.linalg.cholesky(cov + 1e-10 * np.eye(2))
    particles = mean[:, :, None] + factor @ nodes.T
    last = PHYSICS.visit(particles[:, 0], well[:, None])
    first = np.zeros_like(last, dtype=np.int8)
    target = -well[:, None]
    if central is not None:
        particles = mean[:, :, None] + factor @ D.COLLOCATION.T
        x, y = nodes.T
        terms = np.stack((x, y, x * x / 2, x * y, y * y / 2))
    for j in LEADS:
        particles = D.advance(
            particles, phase[:, None] + (j - 1) * D.ANGLE_STEP, config, 4
        )
        x = particles[:, 0]
        if central is not None:
            x = central[:, j - 1 : j] + (x @ D.FUNCTIONALS) @ terms
        last, first = PHYSICS.record_entry(x, last, first, target, j)
    return histogram(first)


def collapse(probability):
    return np.column_stack(
        (probability[:, :3].sum(1), probability[:, 3:16].sum(1), probability[:, 16])
    )


def group_records(row, raw, center, scale, prior, mixture, condition, controls):
    initial, state, noise, _ = raw
    config = np.asarray(row["config"])
    reported = config.copy()
    if condition == "damping_bias":
        reported[0] *= 1.05
    clean = state[..., 0]
    observed = clean + 0.10 * scale * noise
    history, well, valid, phase = study.observations(
        observed, initial[:, 2], center, scale
    )
    context = (reported - study.NOMINAL) / study.SPREAD
    neural = np.concatenate(
        (history, np.broadcast_to(context, (*history.shape[:-1], 3))), axis=-1
    )[valid]
    core = base.well_history(clean)
    switches = np.where(
        (core[:, 1:] != core[:, :-1]) & (core[:, :-1] != 0), core[:, 1:], 0
    )
    record = {
        "well": well,
        "available": valid,
        "switch": np.pad(switches, ((0, 0), (1, 0))),
    }
    leads, labels = study.study.timing.timing_labels(record)
    windows, angle, side = observed[:, HISTORY][valid], phase[valid], well[valid]
    features = {key: [] for key in ("central", "cheb_stt", "direct", "direct_bins")}
    if controls:
        features.update(direct64=[], adaptive=[], stream=[], mixture=[])
        stream_mean, stream_cov, _ = streaming(
            observed, initial[:, 2], reported, 0.10 * scale, prior
        )
        stream_mean, stream_cov = stream_mean[valid], stream_cov[valid]
        mix_m, mix_c, mix_w = mixture
        m, c, weights = streaming(
            np.repeat(observed, 2, axis=0),
            np.repeat(initial[:, 2], 2),
            reported,
            0.10 * scale,
            (np.tile(mix_m, (len(observed), 1)), np.tile(mix_c, (len(observed), 1, 1))),
            np.log(mix_w),
        )
        m = m.reshape(len(observed), 2, -1, 2).transpose(0, 2, 1, 3)[valid]
        c = c.reshape(len(observed), 2, -1, 2, 2).transpose(0, 2, 1, 3, 4)[valid]
        weights = weights[valid]
    selected, elapsed = 0, {}
    for start in range(0, len(windows), 512):
        section = slice(start, start + 512)
        p, w = angle[section], side[section]

        def timed(key, fn, *args):
            t = perf_counter()
            value = fn(*args)
            elapsed[key] = elapsed.get(key, 0.0) + perf_counter() - t
            return value

        mean, cov = timed(
            "window_filter",
            D.posterior,
            windows[section],
            p,
            reported,
            0.10 * scale,
            prior,
        )
        central = timed("central", central_path, mean, p, reported)
        args = (mean, cov, p, w, reported)
        direct = timed("direct16", first_entries, *args, D.PARTICLES)
        cheb = timed("cheb16", first_entries, *args, D.PARTICLES, central)
        values = {
            "central": central * (-w[:, None]) / scale,
            "cheb_stt": collapse(cheb),
            "direct": collapse(direct),
            "direct_bins": direct,
        }
        if controls:
            d64 = timed("direct64", first_entries, *args, NODES64)
            risk = values["direct"][:, 1]
            margin = np.min(np.abs(np.abs(central) - base.CORE), axis=1)
            escalate = ((risk > 0.0) & (risk < 1.0)) | (margin < 0.025)
            selected += int(escalate.sum())
            adaptive = direct.copy()
            if np.any(escalate):
                sparse = timed(
                    "adaptive_refine64",
                    first_entries,
                    mean[escalate],
                    cov[escalate],
                    p[escalate],
                    w[escalate],
                    reported,
                    NODES64,
                )
                np.testing.assert_array_equal(sparse, d64[escalate])
                adaptive[escalate] = sparse
            mix_prediction = timed(
                "mixture_direct16",
                first_entries,
                m[section].reshape(-1, 2),
                c[section].reshape(-1, 2, 2),
                np.repeat(p, 2),
                np.repeat(w, 2),
                reported,
                D.PARTICLES[:8],
            ).reshape(-1, 2, 17)
            weighted = (mix_prediction * weights[section, :, None]).sum(1)
            np.testing.assert_allclose(weighted.sum(1), 1.0, rtol=0, atol=1e-12)
            values.update(
                direct64=d64,
                adaptive=adaptive,
                mixture=weighted,
                stream=timed(
                    "stream_direct16",
                    first_entries,
                    stream_mean[section],
                    stream_cov[section],
                    p,
                    w,
                    reported,
                    D.PARTICLES,
                ),
            )
        for key, value in values.items():
            features[key].append(value.astype(np.float32))
    features = {key: np.concatenate(chunks) for key, chunks in features.items()}
    central = features.pop("central")
    record.update(
        history=neural.astype(np.float32),
        central=central,
        forecasts=features,
        leads=leads,
        labels=labels,
        elapsed=elapsed,
        n_escalated=selected,
        origins=int(valid.sum()),
    )
    return record


def combine(records):
    keys = ("well", "available", "switch", "history", "central", "leads", "labels")
    return {key: np.concatenate([r[key] for r in records]) for key in keys} | {
        "forecasts": {
            key: np.concatenate([r["forecasts"][key] for r in records])
            for key in records[0]["forecasts"]
        }
    }


def score_alerts(scores, record, threshold):
    """Credit the first target entry, provided it is timely and has not been claimed."""
    valid = record["available"]
    active = valid & np.isfinite(scores) & (scores >= threshold)
    starts = active & ~np.pad(active[:, :-1], ((0, 0), (1, 0)))
    stats = np.zeros((len(active), 6), dtype=int)
    stats[:, 1] = np.count_nonzero(record["switch"][:, FULL], axis=1)
    stats[:, 3] = starts.sum(1)
    stats[:, 4] = len(base.MONITOR)
    stats[:, 5] = valid.sum(1)
    credited = []
    for row, mask in enumerate(starts):
        used = set()
        for j in np.flatnonzero(mask):
            lead = record["leads"][row, j]
            event = base.MONITOR[j] + lead
            if base.LEAD_MIN <= lead <= base.LEAD_MAX and event not in used:
                used.add(event)
                if FULL[event]:
                    stats[row, 0] += 1
                    credited.append(int(lead))
            else:
                stats[row, 2] += 1
    return stats, credited


def metrics(counts, leads):
    result = base.rates(counts)
    if not result["events"]:
        result["recall"] = None
    result["median_lead"] = float(np.median(leads)) if leads else None
    return result


def calibrate(scores, record):
    """Highest timely recall under 4 uncredited alerts per 100 periods in calibration."""
    values = scores[record["available"]]
    quantiles = np.quantile(values, np.linspace(0, 1, 101))
    top = np.sort(values)[-max(1, int(0.02 * len(values))) :]
    thresholds = np.r_[np.unique(np.r_[quantiles, top]), np.inf]
    best, threshold, result = None, np.inf, None
    for t in thresholds:
        counts, leads = score_alerts(scores, record, t)
        info = metrics(counts, leads)
        if info["uncredited_per_100_periods"] <= 4.0:
            rank = (info["hits"], -info["uncredited"], t)
            if best is None or rank > best:
                best, threshold, result = rank, float(t), info
    return threshold, result


def verify():
    study.study.timing.verify_timing_labels()
    switch = np.zeros((1, base.TICKS), dtype=int)
    # Tick 40 sees a too-soon target at 42 and a second target at 49.
    switch[0, [42, 45, 49]] = [1, -1, 1]
    observed = {
        "switch": switch,
        "well": -np.ones((1, len(base.MONITOR)), dtype=int),
        "available": np.ones((1, len(base.MONITOR)), dtype=bool),
    }
    observed["leads"], _ = study.study.timing.timing_labels(observed)
    scores = np.zeros_like(observed["leads"], dtype=float)
    scores[0, 40 - base.FIRST] = 1
    counts, _ = score_alerts(scores, observed, 0.5)
    assert counts[0, 0] == 0 and counts[0, 2] == 1
    scores[0, 46 - base.FIRST] = 1
    counts, _ = score_alerts(scores, observed, 0.5)
    assert counts[0, 0] == 0 and counts[0, 2] == 2
    scores[0, 45 - base.FIRST] = 1
    counts, credited = score_alerts(scores, observed, 0.5)
    assert counts[0, 0] == 1 and credited == [4]
    mean = np.array([[0.7, -0.1], [-0.4, 0.35]])
    cov = np.broadcast_to(np.diag([0.012, 0.023]), (2, 2, 2))
    angle, well, config = np.array([0.36, 0.5]), np.array([1, -1]), study.NOMINAL
    central = central_path(mean, angle, config)
    reference, forecast, _ = D.forecast(mean, cov, angle, well, config, reference=True)
    np.testing.assert_array_equal(central, reference)
    for key, extra in (("direct", None), ("cheb_stt", central)):
        p = first_entries(mean, cov, angle, well, config, D.PARTICLES, extra)
        np.testing.assert_array_equal(p.sum(1), 1.0)
        np.testing.assert_array_equal(collapse(p), forecast[key])
    assert np.array_equal(D.PARTICLES, NODES64[:16])
