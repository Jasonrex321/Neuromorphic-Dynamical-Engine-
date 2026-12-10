"""Prototype a compiled observer and profile the state-filter likelihood."""
from time import perf_counter_ns

import numpy as np
from numba import njit
from scipy.optimize import differential_evolution, minimize

from build_data import F, PRIOR, SCALE, OUT, native
from search_gru import calibrate, dump, load, metric, score
from search_physics import fitted_prediction, subsets


@njit(inline="always")
def rhs(state, damping, force):
    x = state[0]
    v = state[1]
    curvature = 1. - 3. * x*x
    return np.array((v, x-x*x*x-damping*v+force,
                     state[4], state[5],
                     curvature*state[2]-damping*state[4],
                     curvature*state[3]-damping*state[5]))


@njit
def observer(readings, first_phase, config, sd, initial_mean, initial_cov, process=0.):
    """Filter each history and return posterior state plus innovation loss."""
    damping, drive, omega = config
    count, ticks = readings.shape
    means = np.empty((count, 2))
    covs = np.empty((count, 2, 2))
    likelihood = 0.
    variance = sd*sd
    dtheta = 2*np.pi/64
    h = dtheta/omega
    for row in range(count):
        x, v = initial_mean
        p, q, r, s = initial_cov[0, 0], initial_cov[0, 1], initial_cov[1, 0], initial_cov[1, 1]
        for tick in range(ticks):
            residual = readings[row, tick]-x
            innovation_variance = p+variance
            likelihood += .5*(np.log(innovation_variance)+residual*residual/innovation_variance)
            a, b = p/innovation_variance, r/innovation_variance
            x += a*residual
            v += b*residual
            p, q, r, s = (
                (1-a)*(1-a)*p+variance*a*a,
                (1-a)*(q-b*p)+variance*a*b,
                (1-a)*(r-b*p)+variance*a*b,
                s-b*(q+r)+b*b*(p+variance),
            )
            if tick+1 == ticks:
                continue
            state = np.array((x, v, 1., 0., 0., 1.))
            phase = first_phase[row]+tick*4*dtheta
            for sub in range(4):
                start = phase+sub*dtheta
                f0 = drive*np.cos(start)
                fm = drive*np.cos(start+dtheta/2)
                f1 = drive*np.cos(start+dtheta)
                k1 = rhs(state, damping, f0)
                k2 = rhs(state+h/2*k1, damping, fm)
                k3 = rhs(state+h/2*k2, damping, fm)
                k4 = rhs(state+h*k3, damping, f1)
                state += h/6*(k1+2*k2+2*k3+k4)
            x, v, j00, j01, j10, j11 = state
            jp, jq = j00*p+j01*r, j00*q+j01*s
            jr, js = j10*p+j11*r, j10*q+j11*s
            p, q, r, s = (jp*j00+jq*j01+process*variance,
                          jp*j10+jq*j11, jr*j00+js*j01, jr*j10+js*j11+process*variance)
        means[row, 0], means[row, 1] = x, v
        covs[row, 0, 0], covs[row, 1, 1] = p, s
        covs[row, 0, 1] = (q+r)/2
        covs[row, 1, 0] = (q+r)/2
    return means, covs, likelihood


def validate_and_time():
    data = load("test")
    rng = np.random.default_rng(829911)
    timings = {"reference": [], "compiled": [], "reference_through_direct64": [], "compiled_through_direct64": []}
    errors = {"mean": 0., "covariance": 0., "direct64_probability": 0.}
    for group in np.unique(data["groups"]):
        rows = np.flatnonzero(data["groups"] == group)
        idx, ticks = np.where(data["available"][rows])
        choose = rng.choice(len(idx), 96, replace=False)
        tr, cols = rows[idx[choose]], ticks[choose]
        x = data["observed"][tr[:, None], F.HISTORY[cols]]
        phase, side, config = data["phase"][tr, cols], data["well"][tr, cols], data["reported"][tr[0]]
        args = x, phase, config, .10*SCALE, PRIOR
        ref_m, ref_p = F.D.posterior(*args)
        approx_m, approx_p, _ = observer(x, phase-15*F.D.ANGLE_STEP, config, .10*SCALE, *PRIOR)
        errors["mean"] = max(errors["mean"], float(np.max(np.abs(ref_m-approx_m))))
        errors["covariance"] = max(errors["covariance"], float(np.max(np.abs(ref_p-approx_p))))
        a = native.forecast(ref_m, ref_p, phase, side, config, F.NODES64, chebyshev=False)[1]
        b = native.forecast(approx_m, approx_p, phase, side, config, F.NODES64, chebyshev=False)[1]
        errors["direct64_probability"] = max(errors["direct64_probability"], float(np.max(np.abs(a-b))))
        for k in range(16):
            piece = slice(k, k+1)
            for new in rng.permutation([False, True]):
                start = perf_counter_ns()
                if new:
                    m, p, _ = observer(x[piece], phase[piece]-15*F.D.ANGLE_STEP, config, .10*SCALE, *PRIOR)
                else:
                    m, p = F.D.posterior(x[piece], phase[piece], config, .10*SCALE, PRIOR)
                filtered = perf_counter_ns()
                native.forecast(m, p, phase[piece], side[piece], config, F.NODES64, chebyshev=False)
                end = perf_counter_ns()
                tag = "compiled" if new else "reference"
                timings[tag].append((filtered-start)*1e-6)
                timings[tag+"_through_direct64"].append((end-start)*1e-6)
    assert errors["mean"] < 1e-11 and errors["covariance"] < 1e-11
    dump("compiled_observer.json", dict(parity=errors, origins_compared=768, latency={
        k: dict(p50_ms=float(np.median(v)), p95_ms=float(np.quantile(v, .95)), n=len(v), durations_ms=v)
        for k, v in timings.items()}))


def estimate(data, group, idx, split):
    config = data["actual"][idx[0]]
    results = {}
    for ticks in (16, 48, 96):
        n_windows = 1 if ticks == 16 else 4
        learning = idx[:n_windows]
        window = data["observed"][learning, :ticks]
        phase = data["phase"][learning, 0]-F.base.FIRST*F.D.ANGLE_STEP
        sigma = (.25 if split == "noise" else .10)*SCALE
        bounds = ((.10, .32), (.20, .40))
        calls = []

        def delta(theta):
            _, _, likelihood = observer(window, phase, np.r_[theta, config[2]], sigma, *PRIOR)
            calls.append([*map(float, theta), likelihood])
            return likelihood

        def result(theta, loss):
            return dict(damping=float(theta[0]), drive=float(theta[1]), loss=float(loss),
                        function_calls=len(calls), trace=calls.copy(), damping_truth=config[0], drive_truth=config[1])

        grid = np.linspace(*bounds[0], 45)
        losses = [delta([damping, config[1]]) for damping in grid]
        selected = int(np.argmin(losses))
        results[f"profile_{ticks}"] = result([grid[selected], config[1]], losses[selected])
        calls.clear()
        for initial in ([.2, .3], [.12, .22], [.30, .36]):
            minimize(delta, initial, bounds=bounds, method="L-BFGS-B", options={"maxfun": 44})
        outcomes = min(calls, key=lambda item: item[-1])
        results[f"multistart_{ticks}"] = result(outcomes[:2], outcomes[2])
        calls.clear()
        de = differential_evolution(delta, bounds, popsize=5, maxiter=8, polish=False, rng=829312,
                                    atol=0, tol=0)
        minimize(delta, de.x, bounds=bounds, method="L-BFGS-B", options={"maxfun": 30})
        outcomes = min(calls, key=lambda item: item[-1])
        results[f"DE_{ticks}"] = result(outcomes[:2], outcomes[2])
        calls.clear()
    return results


def likelihood_fit():
    outcomes, estimators, score_data = {}, {}, {}
    for split in ("calibrate", "test", "noise"):
        data = load(split)
        groups = subsets(data, split)
        estimators[split] = {group: estimate(data, group, idx, split) for group, (idx, _) in groups.items()}
        use = np.concatenate([idx for _, idx in groups.values()])
        reduced = {key: data[key][use] for key in ("available", "leads", "switch", "groups")}
        options = ("nominal", "oracle", *next(iter(estimators[split].values())).keys())
        score_data[split] = reduced, {option: fitted_prediction(data, groups, estimators[split], option)[use]
                                     for option in options}
        print("likelihood fit", split, flush=True)
    cal, candidates = score_data["calibrate"]
    thresholds = {name: calibrate(value, cal) for name, value in candidates.items()}
    for split, (record, candidates) in score_data.items():
        results = {}
        for name, candidate in candidates.items():
            metrics = metric(*score(candidate, record, thresholds[name]))
            if name in next(iter(estimators[split].values())):
                values = [group[name] for group in estimators[split].values()]
                for par in ("damping", "drive"):
                    metrics[f"{par}_rmse"] = float(np.sqrt(np.mean([(v[par]-v[f"{par}_truth"])**2 for v in values])))
                metrics["average_likelihood_calls"] = float(np.mean([v["function_calls"] for v in values]))
            results[name] = metrics
        outcomes[split] = results
    dump("likelihood_fit.json", outcomes)
    dump("likelihood_fit_traces.json", estimators)


if __name__ == "__main__":
    validate_and_time()
    likelihood_fit()

