"""Compiled causal Duffing estimation and first-entry integration."""

import numpy as np
from numba import njit

ANGLE = 2 * np.pi / 16
LOG_MIN, LOG_MAX = np.log(0.08), np.log(0.40)
LOG_NOMINAL = np.log(0.20)


@njit
def rk(x, v, gamma, phase, drive, frequency, substeps):
    h = ANGLE / substeps / frequency
    da = ANGLE / substeps
    for s in range(substeps):
        a = phase + s * da
        f0, fm, f1 = (
            drive * np.cos(a),
            drive * np.cos(a + da * 0.5),
            drive * np.cos(a + da),
        )
        k1 = x - x * x * x - gamma * v + f0
        x2, v2 = x + 0.5 * h * v, v + 0.5 * h * k1
        k2 = x2 - x2 * x2 * x2 - gamma * v2 + fm
        x3, v3 = x + 0.5 * h * v2, v + 0.5 * h * k2
        k3 = x3 - x3 * x3 * x3 - gamma * v3 + fm
        x4, v4 = x + h * v3, v + h * k3
        k4 = x4 - x4 * x4 * x4 - gamma * v4 + f1
        x += h / 6 * (v + 2 * v2 + 2 * v3 + v4)
        v += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x, v


@njit
def posterior(
    windows, phase, drive, frequency, sd, prior, cov0, logs, log_sd, q, observe
):
    n, h = windows.shape
    mean = np.empty((n, 3))
    cov = np.empty((n, 3, 3))
    likelihood = np.zeros(n)
    for i in range(n):
        m = np.array([prior[0], prior[1], logs[i]])
        c = np.zeros((3, 3))
        c[:2, :2] = cov0
        c[2, 2] = log_sd * log_sd
        jac = np.eye(3)
        for t in range(h):
            if observe[i, t]:
                s = c[0, 0] + sd * sd
                e = windows[i, t] - m[0]
                likelihood[i] -= 0.5 * (np.log(s) + e * e / s)
                k = c[:, 0] / s
                m += k * e
                m[2] = min(max(m[2], LOG_MIN), LOG_MAX)
                r = np.eye(3)
                r[:, 0] -= k
                c = r @ c @ r.T + sd * sd * np.outer(k, k)
            if t + 1 < h:
                a = phase[i] + (t - h + 1) * ANGLE
                g = np.exp(m[2])
                x, v = rk(m[0], m[1], g, a, drive, frequency[i], 4)
                for j in range(3):
                    e = 1e-6
                    xa, va = rk(
                        m[0] + (e if j == 0 else 0),
                        m[1] + (e if j == 1 else 0),
                        g * np.exp(e if j == 2 else 0),
                        a,
                        drive,
                        frequency[i],
                        4,
                    )
                    xb, vb = rk(
                        m[0] - (e if j == 0 else 0),
                        m[1] - (e if j == 1 else 0),
                        g * np.exp(-e if j == 2 else 0),
                        a,
                        drive,
                        frequency[i],
                        4,
                    )
                    jac[0, j], jac[1, j] = (xa - xb) / (2 * e), (va - vb) / (2 * e)
                m[0], m[1] = x, v
                c = jac @ c @ jac.T
                c[2, 2] += q * q
        mean[i] = m
        cov[i] = 0.5 * (c + c.T)
    return mean, cov, likelihood


@njit
def propagate(states, phase, drive, frequency, direction, substeps, early_exit):
    n, count, _ = states.shape
    end = np.zeros((n, count), np.int8)
    for i in range(n):
        for j in range(count):
            x, v, g = states[i, j]
            log = min(max(g, LOG_MIN), LOG_MAX)
            gamma = np.exp(log)
            last = 1 if x >= 0.4 else -1 if x <= -0.4 else direction[i]
            for h in range(1, 17):
                x, v = rk(
                    x,
                    v,
                    gamma,
                    phase[i] + (h - 1) * ANGLE,
                    drive,
                    frequency[i],
                    substeps,
                )
                current = 1 if x >= 0.4 else -1 if x <= -0.4 else last
                if end[i, j] == 0 and current != last and current == -direction[i]:
                    end[i, j] = h
                    if early_exit:
                        break
                last = current
    return end


@njit
def central(mean, phase, drive, frequency):
    out = np.empty((len(mean), 16))
    for i in range(len(mean)):
        x, v, log = mean[i]
        g = np.exp(log)
        for h in range(16):
            x, v = rk(x, v, g, phase[i] + h * ANGLE, drive, frequency[i], 4)
            out[i, h] = x
    return out


def draw(mean, cov, nodes, fixed=False):
    if fixed:
        factor = np.linalg.cholesky(cov[:, :2, :2] + 1e-10 * np.eye(2))
        states = np.broadcast_to(mean[:, None, :], (len(mean), len(nodes), 3)).copy()
        states[:, :, :2] += nodes[:, :2] @ factor.transpose(0, 2, 1)
        return states
    factor = np.linalg.cholesky(cov + 1e-10 * np.eye(3))
    return mean[:, None, :] + nodes @ factor.transpose(0, 2, 1)


def bins(entries):
    return np.column_stack([(entries == j).mean(1) for j in (*range(1, 17), 0)])
