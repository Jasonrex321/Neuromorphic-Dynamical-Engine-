"""Direct Physics with every part exposed: state estimator, forecast points and score definition.

With the default Knobs, score() gives the Direct Physics 64 score of the earlier studies exactly: a windowed
extended Kalman filter over the last 16 readings, 64 scrambled Sobol forecast points, and the fraction of
forecasts whose first entry into the opposite well falls 4 to 16 steps ahead.

The knobs:
  sd           sensor noise the estimator assumes, as a fraction of the position scale
  prior_scale  multiplies the prior covariance of the state at the start of the window
  qx, qv       process noise standard deviations added to the position and velocity at each reading step
  inflation    multiplies the posterior standard deviation before the forecast points are placed
  window       number of most recent readings the estimator uses (4 to 16)
  scheme       forecast points: sobol (scrambled quasi-random), random (pseudo-random), sigma (unscented
               points, 2d + 1 of them) or hermite (Gauss-Hermite product rule)
  power        2**power points for sobol and random; hermite uses about as many
  damping_sd   relative standard deviation of the damping sampled in each forecast (0 = reported value)
  drive_sd     relative standard deviation of the drive amplitude sampled in each forecast
  lo, hi       first and last counted step of the first entry
  tilt         step weights exp(tilt * (j - lo) / (hi - lo)), scaled to a maximum of 1
  near         weight of a forecast that never enters, times exp(-distance to the barrier / near_scale)
  near_scale   distance scale of that weight, in position units
"""
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(EVO / "extended-study")]

import numpy as np
from numba import njit
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtri
from scipy.stats import qmc

from build_data import PRIOR, SCALE, F
from forecast_integrators import acceleration, rk4_step

SCHEMES = ("sobol", "random", "sigma", "hermite")
SEED = 621402  # the Sobol seed of the earlier Direct Physics points
CORE = float(F.base.CORE)
STEP_ANGLE = float(F.D.ANGLE_STEP)
OFFSETS = F.base.HISTORY_OFFSETS
TICKS, SUBSTEPS = 16, 4


@dataclass(frozen=True)
class Knobs:
    sd: float = .10
    prior_scale: float = 1.
    qx: float = 0.
    qv: float = 0.
    inflation: float = 1.
    window: int = 16
    scheme: str = "sobol"
    power: int = 6
    damping_sd: float = 0.
    drive_sd: float = 0.
    lo: int = 4
    hi: int = 16
    tilt: float = 0.
    near: float = 0.
    near_scale: float = .1


# ------------------------------------------------------------------ state estimator
def estimate(readings, angle, config, knobs):
    """Windowed extended Kalman filter for one reported setting. Returns mean and covariance at the origin."""
    w = int(knobs.window)
    obs, offsets = readings[:, 16 - w:], OFFSETS[16 - w:]
    mean = np.broadcast_to(PRIOR[0], (len(obs), 2)).copy()
    covariance = np.broadcast_to(PRIOR[1], (len(obs), 2, 2)).copy()
    if knobs.prior_scale != 1:
        covariance = covariance * knobs.prior_scale
    variance = (knobs.sd * SCALE) ** 2
    process = np.diag([knobs.qx ** 2, knobs.qv ** 2]) if knobs.qx or knobs.qv else None
    identity = np.eye(2)
    for index, offset in enumerate(offsets):
        gain = covariance[:, :, 0] / (covariance[:, 0, 0] + variance)[:, None]
        mean += (obs[:, index] - mean[:, 0])[:, None] * gain
        update = np.broadcast_to(identity, covariance.shape).copy()
        update[:, :, 0] -= gain
        covariance = update @ covariance @ update.transpose(0, 2, 1)
        covariance += variance * gain[:, :, None] * gain[:, None, :]
        if offset < 0:
            packed = np.concatenate((mean[:, :, None], np.broadcast_to(identity, covariance.shape)), axis=2)
            propagated = F.D.advance(packed, angle + offset * STEP_ANGLE, config, 4, derivatives=True)
            mean, jacobian = propagated[:, :, 0], propagated[:, :, 1:]
            covariance = jacobian @ covariance @ jacobian.transpose(0, 2, 1)
            if process is not None:
                covariance = covariance + process
    covariance = (covariance + covariance.transpose(0, 2, 1)) / 2
    if knobs.inflation != 1:
        covariance = covariance * knobs.inflation ** 2
    return mean, covariance


# ------------------------------------------------------------------ forecast points
def dimensions(knobs):
    return 4 if knobs.damping_sd > 0 or knobs.drive_sd > 0 else 2


def points(knobs, replicate=0):
    """Standard normal points (members, d) and their weights. Replicate 0 is the default seed."""
    d, m = dimensions(knobs), 2 ** int(knobs.power)
    seed = SEED + 7919 * replicate
    if knobs.scheme == "sobol":
        if d == 2 and replicate == 0:
            z = F.PHYSICS.normal_nodes(int(knobs.power))
        else:
            u = qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(int(knobs.power))
            z = ndtri(np.clip(u, 1e-12, 1 - 1e-12))
        return z, np.full(m, 1. / m)
    if knobs.scheme == "random":
        return np.random.default_rng(seed).standard_normal((m, d)), np.full(m, 1. / m)
    if knobs.scheme == "sigma":
        kappa = 1.
        spread = np.sqrt(d + kappa)
        z = np.vstack([np.zeros(d), spread * np.eye(d), -spread * np.eye(d)])
        weights = np.r_[kappa / (d + kappa), np.full(2 * d, .5 / (d + kappa))]
        return z, weights
    if knobs.scheme == "hermite":
        k = int(np.clip(round(m ** (1 / d)), 2, 16 if d == 2 else 4))
        x, w = hermegauss(k)
        w = w / w.sum()
        grids = np.meshgrid(*([x] * d), indexing="ij")
        weights = np.prod(np.meshgrid(*([w] * d), indexing="ij"), axis=0)
        return np.stack([g.ravel() for g in grids], axis=1), weights.ravel()
    raise ValueError(knobs.scheme)


def step_weights(knobs):
    weights = np.zeros(TICKS + 1)
    lo, hi = int(knobs.lo), int(knobs.hi)
    j = np.arange(lo, hi + 1)
    raw = np.exp(knobs.tilt * (j - lo) / max(hi - lo, 1))
    weights[lo:hi + 1] = raw / raw.max()
    return weights


# ------------------------------------------------------------------ forecasts
@njit(cache=True, fastmath={"contract"})
def _scores(particles, phase, well, damping, drive, frequency, gmul, amul, weights, tick_weight,
            near, inv_scale, core, step_angle, substeps, ticks):
    """Weighted score per origin; the integration matches forecast_integrators._integrate (RK4)."""
    origins, _, members = particles.shape
    out = np.zeros(origins)
    steps = ticks * substeps
    cs = np.empty(steps + 1)
    cm = np.empty(steps)
    for o in range(origins):
        delta = step_angle / substeps
        h = delta / frequency[o]
        start = phase[o]
        for s in range(steps + 1):
            cs[s] = np.cos(start + s * delta)
        for s in range(steps):
            cm[s] = np.cos(start + (s + 0.5) * delta)
        target = -well[o]
        total = 0.
        for m in range(members):
            dmp = damping[o] * gmul[m]
            drv = drive[o] * amul[m]
            x = particles[o, 0, m]
            v = particles[o, 1, m]
            last = 1 if x >= core else (-1 if x <= -core else well[o])
            entry = 0
            best = -1e300
            for s in range(steps):
                force = drv * cs[s]
                a = acceleration(x, v, dmp, force)
                x, v = rk4_step(x, v, h, dmp, drv * cm[s], drv * cs[s + 1], a)
                if (s + 1) % substeps == 0:
                    current = 1 if x >= core else (-1 if x <= -core else last)
                    if current == target and current != last:
                        entry = (s + 1) // substeps
                        break
                    last = current
                    sx = x * target
                    if sx > best:
                        best = sx
            if entry > 0:
                total += weights[m] * tick_weight[entry]
            elif near > 0:
                total += weights[m] * near * np.exp(-max(core - best, 0.) * inv_scale)
        out[o] = total
    return out


def _forecast(mean, covariance, angle, side, config, z, weights, knobs, tick_weight, near=None, scale=None):
    factor = np.linalg.cholesky(covariance + 1e-10 * np.eye(2))
    particles = mean[:, :, None] + factor @ z[:, :2].T
    n = len(mean)
    gmul = np.maximum(1 + knobs.damping_sd * z[:, 2], 0.) if z.shape[1] > 2 else np.ones(len(z))
    amul = np.maximum(1 + knobs.drive_sd * z[:, 3], 0.) if z.shape[1] > 3 else np.ones(len(z))
    near = knobs.near if near is None else near
    scale = knobs.near_scale if scale is None else scale
    return _scores(np.ascontiguousarray(particles), np.ascontiguousarray(angle, dtype=np.float64),
                   np.ascontiguousarray(side, dtype=np.int64), np.full(n, float(config[0])),
                   np.full(n, float(config[1])), np.full(n, float(config[2])), gmul, amul, weights, tick_weight,
                   float(near), 1. / float(scale), CORE, STEP_ANGLE, SUBSTEPS, TICKS)


def groups(record):
    """Origins that share one reported setting."""
    keys = record["reported"]
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return [np.flatnonzero(inverse.ravel() == g) for g in range(inverse.max() + 1)]


def score(record, knobs, replicate=0, features=False, chunk=8192):
    """Score at each available origin (flat), and optionally the features of the calibration layer."""
    z, weights = points(knobs, replicate)
    tick_weight = step_weights(knobs)
    flat = np.empty(len(record["angle"]))
    extra = np.empty((len(flat), 3)) if features else None
    unit = np.ones((1, 2)) * 0, np.ones(1)
    for idx in groups(record):
        config = record["reported"][idx[0]]
        for start in range(0, len(idx), chunk):
            part = idx[start:start + chunk]
            mean, cov = estimate(record["readings"][part], record["angle"][part], config, knobs)
            flat[part] = _forecast(mean, cov, record["angle"][part], record["side"][part], config, z, weights,
                                   knobs, tick_weight)
            if features:
                central = _forecast(mean, np.zeros_like(cov), record["angle"][part], record["side"][part], config,
                                    unit[0], unit[1], Knobs(), np.r_[0., np.ones(TICKS)], near=1., scale=.1)
                extra[part] = np.column_stack((central, .5 * np.log(cov[:, 0, 0]), .5 * np.log(cov[:, 1, 1])))
    return (flat, extra) if features else flat


def unpack(flat, record):
    out = np.full(record["available"].shape, np.nan)
    out[record["available"]] = flat
    return out


# ------------------------------------------------------------------ calibration layer
def design_matrix(flat, extra):
    p = np.clip(flat, .005, .995)
    return np.column_stack((np.log(p / (1 - p)), extra))


class Calibration:
    """Logistic regression on the forecast score, the central forecast's distance term and the posterior spread."""

    def __init__(self, coef=None, center=None, scale=None):
        self.coef, self.center, self.scale = coef, center, scale

    def fit(self, flat, extra, target, ridge=1e-3):
        from scipy.optimize import minimize
        x = design_matrix(flat, extra)
        self.center, self.scale = x.mean(0), x.std(0) + 1e-12
        xs = np.column_stack((np.ones(len(x)), (x - self.center) / self.scale))
        y = target.astype(float)

        def loss(c):
            t = xs @ c
            value = np.mean(np.logaddexp(0, t) - y * t) + ridge * np.sum(c[1:] ** 2)
            grad = xs.T @ (1 / (1 + np.exp(-t)) - y) / len(y) + 2 * ridge * np.r_[0, c[1:]]
            return value, grad

        self.coef = minimize(loss, np.zeros(xs.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def __call__(self, flat, extra):
        x = (design_matrix(flat, extra) - self.center) / self.scale
        return 1 / (1 + np.exp(-(self.coef[0] + x @ self.coef[1:])))

    def to_json(self):
        return dict(coef=self.coef.tolist(), center=self.center.tolist(), scale=self.scale.tolist(),
                    features=["log-odds of the forecast score", "central forecast entry or distance term",
                              "log posterior position sd", "log posterior velocity sd"])

    @classmethod
    def from_json(cls, d):
        return cls(np.array(d["coef"]), np.array(d["center"]), np.array(d["scale"]))


def as_dict(knobs):
    return asdict(knobs)


def from_dict(d):
    return Knobs(**{k: d[k] for k in asdict(Knobs())})


__all__ = ["Knobs", "SCHEMES", "score", "unpack", "Calibration", "as_dict", "from_dict", "replace"]
