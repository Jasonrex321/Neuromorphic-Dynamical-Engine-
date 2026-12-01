"""Compare snapped samples with causal updates at measured timestamps."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exploration_study import fast
from exploration_study import robustness_followup as U
from exploration_study import run_exploration as R
from exploration_study import scenarios as S
from exploration_study.verify_exploration import verify_scores


def advance(packed, phase, width, drive, frequency):
    """Integrate position, velocity and filter Jacobian across one interval."""
    angle = width / 4
    dt = (angle / frequency)[:, None, None]

    def field(state, f):
        x, v, log_gamma = state[:, :, 0].T
        gamma = np.exp(log_gamma)
        jac = state[:, :, 1:]
        result = np.zeros_like(state)
        result[:, 0, 0] = v
        result[:, 1, 0] = x - x**3 - gamma * v + f
        result[:, 0, 1:] = jac[:, 1, :]
        result[:, 1, 1:] = (
            (1 - 3 * x * x)[:, None] * jac[:, 0, :]
            - gamma[:, None] * jac[:, 1, :]
            - (gamma * v)[:, None] * jac[:, 2, :]
        )
        return result

    for j in range(4):
        a = phase + j * angle
        s, m, e = [drive * np.cos(a + offset * angle) for offset in (0, 0.5, 1)]
        k1 = field(packed, s)
        k2 = field(packed + 0.5 * dt * k1, m)
        k3 = field(packed + 0.5 * dt * k2, m)
        k4 = field(packed + dt * k3, e)
        packed = packed + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return packed[:, :, 0], packed[:, :, 1:]


def observer(samples, phase, lag, sd, drive, frequency, prior, q):
    count, size = samples.shape
    angle = phase[:, None] + (np.arange(1 - size, 1) - lag) * fast.ANGLE
    mean = np.tile(np.r_[prior[0], fast.LOG_NOMINAL], (count, 1))
    cov = np.zeros((count, 3, 3))
    cov[:, :2, :2] = prior[1]
    cov[:, 2, 2] = S.M.START_LOG_SD**2
    identity = np.broadcast_to(np.eye(3), cov.shape)
    ends = np.column_stack((angle[:, 1:], phase))
    for j in range(size):
        gain = cov[:, :, 0] / (cov[:, 0, 0] + sd**2)[:, None]
        mean += gain * (samples[:, j] - mean[:, 0])[:, None]
        mean[:, 2] = np.clip(mean[:, 2], fast.LOG_MIN, fast.LOG_MAX)
        residual = identity.copy()
        residual[:, :, 0] -= gain
        cov = residual @ cov @ residual.transpose(0, 2, 1)
        cov += sd**2 * gain[:, :, None] * gain[:, None, :]
        width = ends[:, j] - angle[:, j]
        mean, jac = advance(
            np.concatenate((mean[:, :, None], identity), axis=2),
            angle[:, j],
            width,
            drive,
            frequency,
        )
        cov = jac @ cov @ jac.transpose(0, 2, 1)
        cov[:, 2, 2] += q**2 * width / fast.ANGLE
    return mean, (cov + cov.transpose(0, 2, 1)) * 0.5


def prepare(row, norm, q, verify):
    raw = S.raw(row, "irregular", verify)
    initial, _, measurement, noise, _, frequency, _, _ = raw
    rng = np.random.default_rng(row["seed"])
    rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], initial.shape)
    np.testing.assert_array_equal(noise, rng.normal(size=noise.shape))
    rng.random(noise.shape)
    lag = rng.uniform(0, 0.42, noise.shape)
    lag[:, 0] = 0.0
    sd = norm[1] * 0.10
    raw_record = S.features(row, raw, norm, q, "irregular", controls=False)
    valid = raw_record["available"]
    well = raw_record["well"][valid]
    ix, col = np.nonzero(valid)
    tick = S.MONITOR[col]
    current_phase = initial[ix, 2] + S.PHASE[tick]
    x = (measurement + sd * noise)[:, S.M.HISTORY][valid]
    w = frequency[tick]
    if verify:
        zero = np.zeros_like(x[:64])
        ref = S.M.posterior(
            x[:64], current_phase[:64], row["drive"], w[0], sd, norm[2], q
        )
        exact = observer(
            x[:64], current_phase[:64], zero, sd, row["drive"], w[:64], norm[2], q
        )
        for baseline, proposed in zip(ref, exact, strict=True):
            np.testing.assert_allclose(baseline, proposed, rtol=0, atol=1e-10)
    state, cov = observer(
        x, current_phase, lag[:, S.M.HISTORY][valid], sd, row["drive"], w, norm[2], q
    )
    nodes = fast.draw(state, cov, S.NODES[:64])
    bins = fast.bins(
        fast.propagate(nodes, current_phase, row["drive"], w, well, 4, True)
    )
    central = fast.central(state, current_phase, row["drive"], w)
    features = np.column_stack(
        (
            bins,
            central * (-well[:, None]) / norm[1],
            state[:, 2] - fast.LOG_NOMINAL,
            np.sqrt(cov[:, 2, 2]),
        )
    ).astype("f4")
    aware = raw_record | {
        "physics": features,
        "forecasts": {"adaptive": bins[:, 3:16].sum(1)},
    }
    return raw_record, aware


def main(primary, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    models = U.load_models(primary)
    protocols = R.as_json(primary / "protocol.json")
    historic = R.as_json(R.BASELINE / "lock.json")
    n = historic["normalization"]
    norm = n["mean"], n["scale"], (np.array(n["prior_state"]), np.array(n["prior_cov"]))
    q = historic["selected_q"]
    pairs = ((0.259, 1.17), (0.288, 1.279), (0.312, 1.101), (0.352, 1.242))
    cal = [
        r | {"seed": 655000 + i}
        for i, r in enumerate(protocols["seed_manifest"]["calibration"])
    ]
    final = [
        r
        | {"seed": 656000 + i, "drive": pairs[i // 3][0], "frequency": pairs[i // 3][1]}
        for i, r in enumerate(protocols["seed_manifest"]["confirmation"])
    ]
    R.original.dump(
        out / "protocol.json",
        {
            "calibration": cal,
            "confirmation": final,
            "base_lock_sha256": R.digest(primary / "calibration_lock.json"),
            "source_sha256": {
                str(Path(__file__).resolve().relative_to(R.ROOT)): R.digest(
                    Path(__file__)
                )
            },
            "definition": "Known causal timestamps, no readout refit. Separate thresholds calibrated using only matching prior conditions.",
        },
    )

    def score(rows):
        snapped, aware = zip(
            *(prepare(row, norm, q, True) for row in rows), strict=True
        )
        data, a = R.score(snapped, {U.ARM: models})
        other, b = R.score(aware, {U.ARM: models})
        for name, value in data.items():
            np.testing.assert_array_equal(value, other[name])
        return data, {
            f"{side}_{k}": v
            for side, vals in (("snapped", a), ("aware", b))
            for k, v in vals.items()
        }

    data, values = score(cal)
    print("Timestamp calibration generated", flush=True)
    thresholds = {k: R.F.calibrate(v, data)[0] for k, v in values.items()}
    R.original.dump(
        out / "lock.json",
        {
            "protocol_sha256": R.digest(out / "protocol.json"),
            "thresholds": {
                k: t if np.isfinite(t) else "inf" for k, t in thresholds.items()
            },
        },
    )
    data, values = score(final)
    result, counts = {}, {}
    for key, p in values.items():
        result[key], counts[key] = R.summarize(data, p, thresholds[key])
    np.savez_compressed(
        out / "confirmation.npz",
        **data,
        **{f"score_{k}": v for k, v in values.items()},
        **{f"count_{k}": v for k, v in counts.items()},
    )
    verify_scores(out / "confirmation.npz", result, thresholds)
    R.original.dump(out / "results.json", result)
    R.original.dump(
        out / "completed.json",
        {
            "result_sha256": R.digest(out / "results.json"),
            "confirmation_sha256": R.digest(out / "confirmation.npz"),
        },
    )
    print(
        {
            k: (v["hits"], v["events"], v["uncredited_per_100_periods"])
            for k, v in result.items()
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.primary, args.out)
