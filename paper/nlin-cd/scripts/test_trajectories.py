"""Re-generate the 720 fairness-test initial states from the archived seeds and follow each one
for many drive periods with fixed-step RK4 (8 substeps per sample, 16 samples per period).
Reports per setting: eligible reference switches (samples 32..147) as a reproduction check,
finite-time Lyapunov exponent over the 160-sample record, long-run Lyapunov exponent,
stroboscopic period of the long-run motion, and long-run switch rate.
Usage: python test_trajectories.py PROTOCOL_JSON LONG_PERIODS OUT_JSON"""
import sys, json
import numpy as np
proto = json.load(open(sys.argv[1])); LONG = int(sys.argv[2])
rows = proto['trajectories']
P, I, G = [], [], []
for r in rows:
    rng = np.random.default_rng(r['seed'])
    init = rng.uniform([-1.5, -1, 0], [1.5, 1, 2*np.pi], (r['n'], 3))
    P += [r['config']]*r['n']; I.append(init); G += [r['id']]*r['n']
P = np.array(P); I = np.vstack(I); G = np.array(G)
g, A, w = P.T; ph = I[:, 2]
x, v = I[:, 0].copy(), I[:, 1].copy(); dx, dv = np.ones_like(x), np.zeros_like(x)
SUB = int(sys.argv[4]) if len(sys.argv) > 4 else 8; h = 2*np.pi/(16*w)/SUB
def f(t, x, v, dx, dv):
    return v, x - x**3 - g*v + A*np.cos(w*t + ph), dv, (1 - 3*x**2)*dx - g*dv
def label(prev, xs):
    return np.where(xs >= .4, 1, np.where(xs <= -.4, -1, prev))
t = np.zeros_like(x); logn = np.zeros_like(x)
lab = label(np.zeros(len(x), int), x); sw = np.zeros((len(x), 16*(LONG+10)+1), bool)
log_test = None; log_tail = np.zeros_like(x); tail_start = 16*(LONG+10) - 16*200
strobe = []
for k in range(1, 16*(LONG+10)+1):
    for _ in range(SUB):
        s = (x, v, dx, dv)
        k1 = f(t, *s); k2 = f(t+h/2, *(a+h/2*b for a, b in zip(s, k1)))
        k3 = f(t+h/2, *(a+h/2*b for a, b in zip(s, k2))); k4 = f(t+h, *(a+h*b for a, b in zip(s, k3)))
        x, v, dx, dv = (a + h/6*(b1+2*b2+2*b3+b4) for a, b1, b2, b3, b4 in zip(s, k1, k2, k3, k4)); t = t + h
    new = label(lab, x); sw[:, k] = (new != lab) & (lab != 0); lab = new
    if k % 16 == 0:
        n = np.hypot(dx, dv); dx, dv = dx/n, dv/n; logn += np.log(n)
        if k == 160: log_test = logn.copy()
        if k == tail_start: log_tail = logn.copy()
        if k > tail_start: strobe.append(np.c_[x, v])
T = 2*np.pi/w
ftle = log_test/(10*T); lam = (logn - log_tail)/(200*T)
S = np.array(strobe)
period = np.array([next((p for p in range(1, 101) if np.max(np.abs(S[p:, i]-S[:-p, i])) < 1e-5), 0) for i in range(len(x))])
elig = sw[:, 32:148].sum(1); test_sw = sw[:, 1:161].sum(1)
late = sw[:, tail_start+1:].sum(1)/200.
out = {}
for r in rows:
    m = G == r['id']
    out[r['id']] = dict(config=r['config'], eligible_switches=int(elig[m].sum()),
        ftle_median=float(np.median(ftle[m])), ftle_q=[float(q) for q in np.quantile(ftle[m], [.1, .9])],
        long_lambda_median=float(np.median(lam[m])), long_lambda_range=[float(lam[m].min()), float(lam[m].max())],
        frac_chaotic=float(np.mean(lam[m] > 0.02)), periods=dict(zip(*map(lambda a: a.tolist(), np.unique(period[m], return_counts=True)))),
        long_switch_rate_per_period=float(late[m].mean()), frac_no_long_switch=float(np.mean(late[m] == 0)),
        record_switches=int(test_sw[m].sum()))
json.dump(out, open(sys.argv[3], 'w'), indent=1)
for k, o in out.items(): print(k, o)
