"""Build the trajectory pools for the extended study. Generates no test data.

Every pool uses new seeds. A pool is simulated once and can then be built several
ways: sensor noise level, a bias in the reported damping, the sensor noise the state
estimator assumes, and the number of Direct Physics forecasts (16, 64 or 256).
"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path.insert(0, str(EVO))

import warnings

import numpy as np
from scipy.stats import qmc

warnings.filterwarnings("ignore", message="The balance properties")

from build_data import CENTER, PRIOR, SCALE, F, native

CACHE = Path(os.environ.get("EXTENDED_STUDY_CACHE", HERE / "data"))
NODE_POWERS = (4, 6, 8)  # 16, 64 and 256 forecasts


def sobol_points(n, low, high, seed):
    return qmc.scale(qmc.Sobol(3, scramble=True, seed=seed).random(n), [low] * 3, [high] * 3)


def to_config(point):
    return (F.study.NOMINAL + F.study.SPREAD * np.asarray(point)).round(6).tolist()


def out_of_range_points():
    points = []
    for dim in range(3):
        for sign in (-1, 1):
            p = [.2 * (-1) ** (dim + 1), -.15, .1]
            p[dim] = 1.3 * sign
            points.append(p)
    return points


def pools():
    """Name -> list of rows. Seeds 940000 and up are new to this study."""
    spec = {
        "pool_in": [dict(config=to_config(p), n=32) for p in sobol_points(88, -.9, .9, 9401)],
        "pool_wide": [dict(config=to_config(p), n=32) for p in sobol_points(44, -1.4, 1.4, 9402)],
        "dev_select": [dict(config=to_config(p), n=48) for p in sobol_points(12, -.8, .8, 9403)],
        "dev_calibrate": [dict(config=to_config(p), n=48) for p in sobol_points(12, -.8, .8, 9404)],
        "dev_out": [dict(config=to_config(p), n=64) for p in out_of_range_points()],
    }
    for k, (name, rows) in enumerate(spec.items()):
        for i, row in enumerate(rows):
            row.update(id=f"{name}_{i}", seed=940000 + 1000 * k + i)
    return spec


def build(row, raw, noise=.10, bias=1., est_sd=.10, node_powers=(6,)):
    """build_data.build_row with every setting exposed."""
    initial, truth, rnd, _ = raw
    config = np.array(row["config"])
    reported = config.copy()
    reported[0] *= bias
    clean = truth[..., 0]
    observed = clean + noise * SCALE * rnd
    history, well, valid, phase = F.study.observations(observed, initial[:, 2], CENTER, SCALE)
    context = (reported - F.study.NOMINAL) / F.study.SPREAD
    history = np.concatenate((history, np.broadcast_to(context, (*history.shape[:-1], 3))), axis=-1)
    core = F.base.well_history(clean)
    switches = np.where((core[:, 1:] != core[:, :-1]) & (core[:, :-1] != 0), core[:, 1:], 0)
    switch = np.pad(switches, ((0, 0), (1, 0)))
    leads, labels = F.study.study.timing.timing_labels(dict(well=well, available=valid, switch=switch))
    readings = observed[:, F.HISTORY][valid]
    angles, sides = phase[valid], well[valid]
    keys = ("central", "cheb", "direct", "margin", *(f"physics{2 ** p}" for p in node_powers))
    values = {k: [] for k in keys}
    nodes = {p: F.PHYSICS.normal_nodes(p) for p in node_powers}
    for start in range(0, len(angles), 512):
        sl = slice(start, start + 512)
        angle, side = angles[sl], sides[sl]
        mean, cov = F.D.posterior(readings[sl], angle, reported, est_sd * SCALE, PRIOR)
        args = (mean, cov, angle, side, reported)
        central, cheb = native.forecast(*args)
        _, direct = native.forecast(*args, chebyshev=False)
        values["central"].append(central * (-side[:, None]) / SCALE)
        values["cheb"].append(F.collapse(cheb))
        values["direct"].append(F.collapse(direct))
        values["margin"].append(np.min(np.abs(-central * side[:, None] - F.base.CORE), axis=1))
        for p in node_powers:
            _, d = native.forecast(*args, nodes[p], chebyshev=False)
            values[f"physics{2 ** p}"].append(d[:, 3:16].sum(1))
    return dict(history=history[valid].astype(np.float32), available=valid, leads=leads, labels=labels,
                switch=switch, groups=np.full(len(well), row["id"]),
                **{k: np.concatenate(v).astype(np.float32) for k, v in values.items()})


ROW_KEYS = {"available", "leads", "labels", "switch", "groups"}


def merge(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def subset(record, rows):
    """Keep the trajectories selected by a boolean row mask."""
    samples = np.repeat(rows, record["available"].sum(1))
    return {k: v[rows] if k in ROW_KEYS else v[samples] for k, v in record.items()}


def _job(args):
    row, variants, drift = args
    raw = F.generate(row, check=True, drift=drift)
    return row["id"], {name: build(row, raw, **kw) for name, kw in variants.items()}, raw[-1]


def build_pool(rows, variants, prefix, workers, drift=False):
    """Simulate rows once, build each variant, and save {prefix}_{variant}.npz."""
    CACHE.mkdir(exist_ok=True)
    targets = {name: CACHE / f"{prefix}_{name}.npz" for name in variants}
    if all(t.exists() for t in targets.values()):
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        done = {i: (parts, check) for i, parts, check in
                pool.imap_unordered(_job, [(r, variants, drift) for r in rows], chunksize=1)}
    for name, target in targets.items():
        np.savez(target, **merge([done[r["id"]][0][name] for r in rows]))
    checks = {i: c for i, (_, c) in done.items()}
    (CACHE / f"{prefix}_truth_checks.json").write_text(json.dumps(checks, indent=1))
    print("built", prefix, list(variants), len(rows), "trajectories", flush=True)


def load(name):
    with np.load(CACHE / f"{name}.npz") as f:
        return dict(f)


DEV_VARIANTS = {f"{label}_est{int(100 * est)}": dict(noise=noise, bias=bias, est_sd=est, node_powers=NODE_POWERS)
                for est in (.10, .175, .25)
                for label, noise, bias in (("nominal", .10, 1.), ("shift", .25, 1.05), ("high", .25, 1.))}
TRAIN_VARIANTS = {"nominal": dict(noise=.10), "high": dict(noise=.25)}


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    spec = pools()
    (HERE / "pools.json").write_text(json.dumps(spec, indent=1) + "\n")
    for name in ("dev_select", "dev_calibrate", "dev_out"):
        build_pool(spec[name], DEV_VARIANTS, name, workers)
    for name in ("pool_in", "pool_wide"):
        build_pool(spec[name], TRAIN_VARIANTS, name, workers)


if __name__ == "__main__":
    main()
