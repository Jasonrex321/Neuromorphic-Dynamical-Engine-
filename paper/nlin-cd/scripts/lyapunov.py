"""Largest Lyapunov exponent and stroboscopic period for the nine test settings.
Fixed-step RK4 on the state and tangent equations, Benettin renormalisation once per drive period.
Usage: python lyapunov.py STEPS_PER_PERIOD TRANSIENT_PERIODS MEASURE_PERIODS"""
import sys, json
import numpy as np
SET = [(0.172,0.291,1.216),(0.233,0.340,1.109),(0.198,0.251,1.274),(0.223,0.304,1.313),(0.184,0.222,1.197),
       (0.203,0.285,1.377),(0.238,0.287,1.187),(0.188,0.345,1.145),(0.213,0.293,1.153),(0.200,0.300,1.200)]
ICS = [(1.0,0.0),(-1.0,0.0),(0.5,0.5),(-0.3,-0.8),(1.4,-0.6)]
n_sub, n_tr, n_me = map(int, sys.argv[1:4])
P = np.array([s for s in SET for _ in ICS]); g, A, w = P.T
X = np.array([ic for _ in SET for ic in ICS], float)
x, v = X[:,0].copy(), X[:,1].copy()
dx, dv = np.ones_like(x), np.zeros_like(x)
T = 2*np.pi/w; h = T/n_sub
def f(t, x, v, dx, dv):
    return v, x - x**3 - g*v + A*np.cos(w*t), dv, (1 - 3*x**2)*dx - g*dv
t = np.zeros_like(x); logsum = np.zeros_like(x); strobe = []
for k in range(n_tr + n_me):
    for _ in range(n_sub):
        k1 = f(t, x, v, dx, dv)
        k2 = f(t+h/2, *(a + h/2*b for a, b in zip((x,v,dx,dv), k1)))
        k3 = f(t+h/2, *(a + h/2*b for a, b in zip((x,v,dx,dv), k2)))
        k4 = f(t+h, *(a + h*b for a, b in zip((x,v,dx,dv), k3)))
        x, v, dx, dv = (a + h/6*(b1 + 2*b2 + 2*b3 + b4) for a, b1, b2, b3, b4 in zip((x,v,dx,dv), k1, k2, k3, k4))
        t = t + h
    n = np.hypot(dx, dv); dx, dv = dx/n, dv/n
    if k >= n_tr:
        logsum += np.log(n); strobe.append(np.c_[x, v])
lam = logsum/(n_me*T)
S = np.array(strobe[-400:])
out = []
for i in range(len(SET)):
    rows = []
    for j in range(len(ICS)):
        r = i*len(ICS)+j; pts = S[:, r]
        per = next((p for p in range(1, 201) if np.max(np.abs(pts[p:]-pts[:-p])) < 1e-6), None)
        rows.append(dict(ic=ICS[j], lam=float(lam[r]), period=per, final_well=int(np.sign(pts[-1,0])),
                         x_range=[float(pts[:,0].min()), float(pts[:,0].max())]))
    out.append(dict(setting=SET[i], runs=rows))
json.dump(out, sys.stdout, indent=1)
