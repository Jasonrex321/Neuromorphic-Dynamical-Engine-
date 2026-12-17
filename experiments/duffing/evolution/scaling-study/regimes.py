"""Long-run regime of a Duffing setting, for choosing the scaling study's test settings.

For each setting, K initial states are drawn from the same distribution as the test
trajectories (x in [-1.5, 1.5], v in [-1, 1], drive phase in [0, 2 pi]). Each is integrated
with fixed-step RK4 on the state and tangent equations (SUB substeps per sample, 16 samples
per drive period) for TRANSIENT + MEASURE drive periods. Reported per setting:

  lam        largest Lyapunov exponent over the last MEASURE periods (Benettin, renormalized
             once per period), per initial state
  late       interwell switches over the last MEASURE periods (labels with the +-0.4 core
             thresholds of the scoring code), per initial state
  record     switches at samples 32..147 of the first 10 periods, the scored part of a test
             record, per initial state

A setting is
  in_well    if every initial state has lam < 0.01 and no late switch,
  chaotic    if at least 90% of initial states have lam > 0.02 and every one has late switches,
  other      otherwise (cross-well periodic orbits, coexistence of chaotic and in-well
             attractors, or borderline cases).
No neural network or warning score is used, so the choice of test settings cannot depend on
the comparison it is used for.
"""
import numpy as np
from numba import njit, prange

NOMINAL = np.array([.2, .3, 1.2])
SPREAD = np.array([.03, .05, .12])
CORE = .4


@njit(cache=True)
def _f(t, x, v, dx, dv, g, A, w, ph):
    return v, x - x ** 3 - g * v + A * np.cos(w * t + ph), dv, (1. - 3. * x * x) * dx - g * dv


@njit(parallel=True, cache=True)
def integrate(cfg, init, sub, transient, measure):
    """cfg (n, 3) gamma, A, omega; init (n, 3) x, v, phase. Returns lam, late, record."""
    n = cfg.shape[0]
    lam = np.zeros(n)
    late = np.zeros(n, np.int64)
    record = np.zeros(n, np.int64)
    total = 16 * (transient + measure)
    for i in prange(n):
        g, A, w = cfg[i, 0], cfg[i, 1], cfg[i, 2]
        x, v, ph = init[i, 0], init[i, 1], init[i, 2]
        dx, dv = 1., 0.
        h = 2 * np.pi / (16 * w) / sub
        t = 0.
        lab = 1 if x >= CORE else (-1 if x <= -CORE else 0)
        logsum = 0.
        for k in range(1, total + 1):
            for _ in range(sub):
                a1, b1, c1, d1 = _f(t, x, v, dx, dv, g, A, w, ph)
                a2, b2, c2, d2 = _f(t + h / 2, x + h / 2 * a1, v + h / 2 * b1, dx + h / 2 * c1, dv + h / 2 * d1, g, A, w, ph)
                a3, b3, c3, d3 = _f(t + h / 2, x + h / 2 * a2, v + h / 2 * b2, dx + h / 2 * c2, dv + h / 2 * d2, g, A, w, ph)
                a4, b4, c4, d4 = _f(t + h, x + h * a3, v + h * b3, dx + h * c3, dv + h * d3, g, A, w, ph)
                x += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
                v += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
                dx += h / 6 * (c1 + 2 * c2 + 2 * c3 + c4)
                dv += h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
                t += h
            new = 1 if x >= CORE else (-1 if x <= -CORE else lab)
            if new != lab and lab != 0:
                if 32 <= k <= 147:
                    record[i] += 1
                if k > 16 * transient:
                    late[i] += 1
            lab = new
            if k % 16 == 0:
                nrm = np.sqrt(dx * dx + dv * dv)
                dx /= nrm
                dv /= nrm
                if k > 16 * transient:
                    logsum += np.log(nrm)
        lam[i] = logsum / (measure * 2 * np.pi / w)
    return lam, late, record


def classify(lam, late):
    if np.all(lam < .01) and np.all(late == 0):
        return "in_well"
    if np.mean(lam > .02) >= .9 and np.all(late > 0):
        return "chaotic"
    return "other"


def screen(configs, k=24, seed=0, sub=8, transient=600, measure=200):
    """configs (m, 3). Returns a list of dicts, one per setting."""
    configs = np.asarray(configs, float)
    rng = np.random.default_rng(seed)
    init = rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], (len(configs) * k, 3))
    cfg = np.repeat(configs, k, axis=0)
    lam, late, record = integrate(cfg, init, sub, transient, measure)
    out = []
    for j, c in enumerate(configs):
        s = slice(j * k, (j + 1) * k)
        out.append(dict(config=[round(float(a), 6) for a in c],
                        a=[round(float(a), 4) for a in (c - NOMINAL) / SPREAD],
                        regime=classify(lam[s], late[s]),
                        lam_median=float(np.median(lam[s])), frac_chaotic=float(np.mean(lam[s] > .02)),
                        late_rate_per_period=float(late[s].mean() / measure),
                        record_switches_per_trajectory=float(record[s].mean())))
    return out
