"""Compare bounded Duffing parameter fits and search informative and difficult settings."""
import argparse
from time import perf_counter

from build_data import F, LOCK, PRIOR, SCALE, build_row, native
from search_gru import archived_models, calibrate, dump, load, metric, probability, score, unpack
from numba import njit
import numpy as np
from scipy.optimize import differential_evolution, least_squares
import torch


@njit
def position_history(parameters, phase, omega, ticks):
    damping, drive = parameters[:2]
    out = np.empty((len(phase), ticks))
    theta = 2 * np.pi / 64
    for k in range(len(phase)):
        x, v = parameters[2 + 2*k:4 + 2*k]
        out[k, 0] = x
        for j in range(1, ticks):
            for i in range(4):
                angle = phase[k] + ((j - 1) * 4 + i) * theta
                a = native.acceleration(x, v, damping, drive * np.cos(angle))
                x, v = native.rk4_step(x, v, theta / omega, damping,
                                        drive * np.cos(angle + theta/2),
                                        drive * np.cos(angle + theta), a)
            out[k, j] = x
    return out


class BudgetExhausted(Exception):
    pass


def calibrate_parameters(observed, phases, true_config, rng, budget, method, known_drive):
    n = len(observed)
    low = np.r_[.06, .15, np.column_stack((np.maximum(observed[:, 0] - .45, -2.4), np.full(n, -2.3))).ravel()]
    high = np.r_[.39, .44, np.column_stack((np.minimum(observed[:, 0] + .45, 2.4), np.full(n, 2.3))).ravel()]
    guesses = np.r_[.2, .30, np.column_stack((observed[:, 0], np.zeros(n))).ravel()]
    active = np.arange(2 + 2*n) if not known_drive else np.r_[0, np.arange(2, 2+2*n)]
    if known_drive:
        guesses[1] = true_config[1]
    low, high, guesses_active = low[active], high[active], guesses[active]
    guesses_active = np.clip(guesses_active, low, high)
    starts = rng.uniform(low, high, (14, len(active)))
    starts[:, 2:] = .45 * starts[:, 2:] + .55 * guesses_active[2:]
    starts[0] = guesses_active
    result, history = None, []
    profile = []
    calls = 0

    def residual(theta):
        nonlocal calls, result
        if calls >= budget:
            raise BudgetExhausted
        calls += 1
        param = guesses.copy()
        param[active] = theta
        output = position_history(param, phases, true_config[2], observed.shape[1])
        values = (output - observed).ravel()
        loss = float(values @ values)
        if result is None or loss < result[0]:
            result = loss, param.copy()
            history.append((calls, loss))
        return values

    def squared(theta):
        values = residual(theta)
        return float(values @ values)

    start_time = perf_counter()
    try:
        if method == "profile":
            state = guesses_active[1:].copy()
            for damping in np.linspace(low[0], high[0], 13):
                trial = lambda x: residual(np.r_[damping, x])
                fitted = least_squares(trial, state, bounds=(low[1:], high[1:]), max_nfev=6)
                state = fitted.x
                profile.append([float(damping), float(fitted.fun @ fitted.fun)])
        elif method == "DE":
            iterations = max(1, int(budget * .50) // len(starts) - 1)
            de = differential_evolution(squared, list(zip(low, high)), init=starts, maxiter=iterations,
                                        polish=False, updating="deferred", rng=rng, tol=0, atol=0)
            least_squares(residual, de.x, bounds=(low, high), max_nfev=budget)
        elif method == "multistart":
            for start in starts:
                least_squares(residual, start, bounds=(low, high), max_nfev=16)
        else:
            raise ValueError(method)
    except BudgetExhausted:
        pass
    loss, fitted = result
    return dict(damping=fitted[0], drive=fitted[1], sse=loss, calls=calls, history=history,
                profile=profile, seconds=perf_counter()-start_time)


def subsets(data, name):
    values = {}
    by_setting = np.unique(data["groups"])
    for g in by_setting:
        idx = np.flatnonzero(data["groups"] == g)
        if name == "calibrate" or name in ("test", "noise"):
            values[g] = (idx[:4], idx[4:])
    return values


def fitted_prediction(data, groups, estimates, option):
    scores = np.full(data["available"].shape, np.nan)
    for group, (_, target) in groups.items():
        reported = data["actual"][target[0]].copy()
        if option == "nominal":
            reported[:2] = [.2, .30]
        elif option != "oracle":
            fit = estimates[group][option]
            reported[:2] = [fit["damping"], fit["drive"]]
        valid = data["available"][target]
        readings = data["observed"][target][:, F.HISTORY][valid]
        phase = data["phase"][target][valid]
        well = data["well"][target][valid]
        pieces = []
        for a in range(0, len(readings), 512):
            sl = slice(a, a+512)
            mean, cov = F.D.posterior(readings[sl], phase[sl], reported, .10 * SCALE, PRIOR)
            _, hist = native.forecast(mean, cov, phase[sl], well[sl], reported, F.NODES64, chebyshev=False)
            pieces.append(hist[:, 3:16].sum(1))
        block = np.full(valid.shape, np.nan)
        block[valid] = np.concatenate(pieces)
        scores[target] = block
    return scores


def fit_study():
    fit_trace, results, assembled = {}, {}, {}
    for split in ("calibrate", "test", "noise"):
        data = load(split)
        groups = subsets(data, split)
        estimates = {}
        for group, (learning, _) in groups.items():
            estimates[group] = {}
            config = data["actual"][learning[0]]
            for ticks, sample_count in ((16, 1), (48, 1), (48, 4)):
                obs = data["observed"][learning[:sample_count], :ticks]
                phase = data["phase"][learning[:sample_count], 0] - F.base.FIRST * F.D.ANGLE_STEP
                for mode, known in (("profile", True), ("multistart", True), ("DE", True),
                                    ("multistart", False), ("DE", False)):
                    seed = 827410 + 7 * ticks + sample_count
                    key = f"{mode}_{'damping' if known else 'joint'}_{ticks}t_{sample_count}w"
                    run = calibrate_parameters(obs, phase, config, np.random.default_rng(seed),
                                               370 if sample_count == 4 else 230, mode, known)
                    estimates[group][key] = run | dict(true_damping=config[0], true_drive=config[1])
        use = np.concatenate([idx for _, idx in groups.values()])
        reduced = {key: data[key][use] for key in ("available", "leads", "switch", "groups")}
        options = ("nominal", "oracle", *next(iter(estimates.values())).keys())
        assembled[split] = reduced, {option: fitted_prediction(data, groups, estimates, option)[use]
                                    for option in options}
        fit_trace[split] = estimates
        print("physics fit", split, len(groups), len(use), flush=True)
        dump("parameter_traces.json", fit_trace)
    record, candidates = assembled["calibrate"]
    thresholds = {name: calibrate(p, record) for name, p in candidates.items()}
    for split, (record, candidates) in assembled.items():
        by_model = {}
        for name, p in candidates.items():
            entry = metric(*score(p, record, thresholds[name]))
            if name in next(iter(fit_trace[split].values())):
                values = [group[name] for group in fit_trace[split].values()]
                for par in ("damping", "drive"):
                    entry[f"{par}_rmse"] = float(np.sqrt(np.mean([(v[par] - v["true_" + par])**2 for v in values])))
                entry["average_solver_seconds"] = float(np.mean([v["seconds"] for v in values]))
                entry["mean_calls"] = float(np.mean([v["calls"] for v in values]))
            entry["threshold"] = thresholds[name] if np.isfinite(thresholds[name]) else "inf"
            by_model[name] = entry
        results[split] = by_model
    dump("parameter_results.json", results)


def domain_search():
    models = archived_models("cheb_stt_gru")
    bounds = ((.165, .245), (.23, .355), (1.075, 1.355))
    threshold = float(LOCK["thresholds"]["cheb_stt_gru"])
    physics_threshold = float(LOCK["thresholds"]["physics64"])
    rng = np.random.default_rng(827601)
    common = rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (8, 3))
    rows = []

    def measure(config, mode, count=10, seed=827603, check=False):
        row = dict(id=mode, config=list(map(float, config)), n=count, seed=seed)
        record, truth = build_row(row, "test", F.generate(row, check=check))
        p = np.mean([probability(net, record, "cheb", 3) for net in models], axis=0)
        q = unpack(record["physics64"], record)
        network = metric(*score(p, record, threshold))
        physics = metric(*score(q, record, physics_threshold))
        # Shrink apparent failures with few events toward a 20% miss rate.
        misses = (network["events"] - network["hits"] + 4) / (network["events"] + 20)
        cost = misses + .045 * max(network["uncredited_per100"] - 5, 0)
        entry = dict(config=row["config"], mode=mode, n=count, seed=seed, failure=cost,
                     cheb=network, physics64=physics, numerical=truth)
        rows.append(entry)
        return cost, entry

    for vector in common:
        measure(vector, "shared")
    for vector in rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (16, 3)):
        measure(vector, "random")
    differential_evolution(lambda x: -measure(x, "DE")[0], bounds, init=common, maxiter=2,
                           polish=False, updating="deferred", tol=0, atol=0, rng=827605)
    for name in ("random", "DE"):
        best = sorted((row for row in rows if row["mode"] in ("shared", name)),
                      key=lambda row: row["failure"], reverse=True)[:3]
        for rank, row in enumerate(best, 1):
            measure(row["config"], f"confirm_{name}_{rank}", 48, 827701, True)
    dump("failure_search.json", rows)


def design_drive():
    bounds = ((.23, .38), (1.0, 1.40))
    rng = np.random.default_rng(827880)
    initial = rng.uniform([-1.4, -.9, 0], [1.4, .9, 2*np.pi], (12, 3))
    new = rng.uniform([-1.4, -.9, 0], [1.4, .9, 2*np.pi], (64, 3))
    rows = []

    def evaluate(config, conditions, mode):
        amplitude, omega = config
        phase = conditions[:, 2]
        n = len(conditions)
        info = np.zeros((2, 2))
        reference = np.r_[.2, amplitude, conditions[:, :2].ravel()]
        for k in range(n):
            params = np.r_[reference[:2], conditions[k, :2]]
            gradient = []
            for idx in range(4):
                offset = np.eye(4)[idx] * 1e-5
                x = position_history(params + offset, phase[k:k+1], omega, 48)
                y = position_history(params - offset, phase[k:k+1], omega, 48)
                gradient.append((x - y).ravel() / (2e-5))
            jacobian = np.asarray(gradient).T
            nuisance, _ = np.linalg.qr(jacobian[:, 2:])
            effect = jacobian[:, :2] - nuisance @ (nuisance.T @ jacobian[:, :2])
            info += effect.T @ effect
        normalized = info / n / (.10*SCALE)**2
        eigenvalues = np.linalg.eigvalsh(normalized)
        value = float(np.log(eigenvalues).sum())
        rows.append(dict(config=list(map(float, config)), mode=mode, n=n, logdet=value,
                         eigenvalues=eigenvalues.tolist()))
        return value

    starts = rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (10, 2))
    for v in starts:
        evaluate(v, initial, "shared")
    for v in rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (40, 2)):
        evaluate(v, initial, "random")
    differential_evolution(lambda x: -evaluate(x, initial, "DE"), bounds, init=starts,
                           maxiter=4, polish=False, tol=0, atol=0,
                           updating="deferred", rng=827885)
    for method in ("random", "DE"):
        best = max((r for r in rows if r["mode"] in ("shared", method)), key=lambda r: r["logdet"])
        evaluate(best["config"], new, "confirm_" + method)
    evaluate([.30, 1.20], new, "confirm_nominal")
    dump("excitation_design.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["fit", "stress", "design", "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("fit", "all"):
        fit_study()
    if args.stage in ("stress", "all"):
        domain_search()
    if args.stage in ("design", "all"):
        design_drive()


if __name__ == "__main__":
    main()

