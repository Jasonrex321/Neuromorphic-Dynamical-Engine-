"""Figures for the paper. Usage: python make_figures.py FAIRNESS_TEST_DIR DATA_DIR FIG_DIR"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.ticker
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
# Classic journal style: black ink, Computer Modern type, boxed axes, inward ticks on all sides
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 9, 'axes.labelsize': 9,
                     'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                     'axes.formatter.use_mathtext': True, 'axes.unicode_minus': True,
                     'axes.linewidth': 0.8, 'axes.edgecolor': 'k', 'axes.labelcolor': 'k',
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                     'xtick.minor.visible': True, 'ytick.minor.visible': True,
                     'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.minor.size': 2, 'ytick.minor.size': 2,
                     'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
                     'legend.frameon': True, 'legend.fancybox': False, 'legend.edgecolor': 'k', 'legend.framealpha': 1,
                     'legend.borderpad': 0.4, 'patch.linewidth': 0.7, 'hatch.linewidth': 0.5,
                     'lines.linewidth': 0.9, 'savefig.dpi': 600})
D, DATA, FIG = map(Path, sys.argv[1:4])
res = json.load(open(D / 'results.json')); proto = json.load(open(D / 'protocol.json'))
reg = json.load(open(DATA / 'regimes.json')); rs = json.load(open(DATA / 'rescore.json'))
# GRU: open (white) bars, solid line, filled circle; direct ensemble: hatched bars, dashed line, open square
BAR = {'gru_tuned': dict(facecolor='white', edgecolor='k', hatch=None),
       'physics_tuned': dict(facecolor='white', edgecolor='k', hatch='//////')}
LINE = {'gru_tuned': dict(color='k', ls='-'), 'physics_tuned': dict(color='k', ls='--')}
MARK = {'gru_tuned': dict(marker='+', color='k', mew=1.2), 'physics_tuned': dict(marker='x', color='k', mew=1.2)}
ids = [r['id'] for r in proto['trajectories']]

# Fig. 1: potential and one reference test trajectory (setting 8 = fair_7, first draw), DOP853 at the archived tolerance
row = proto['trajectories'][7]; g, A, w = row['config']
rng = np.random.default_rng(row['seed']); init = rng.uniform([-1.5, -1, 0], [1.5, 1, 2*np.pi], (row['n'], 3))
noise = rng.normal(size=(row['n'], 161))
k = 0; x0, v0, ph = init[k]; dt = 2*np.pi/(16*w); ts = np.arange(161)*dt
sol = solve_ivp(lambda t, s: [s[1], s[0]-s[0]**3-g*s[1]+A*np.cos(w*t+ph)], (0, ts[-1]), [x0, v0],
                t_eval=ts, method='DOP853', rtol=2e-13, atol=2e-15)
xs = sol.y[0]; SCALE = 0.868855071229289; ys = xs + 0.10*SCALE*noise[k]
lab = np.zeros(161, int); cur = 0
for i, xv in enumerate(xs):
    cur = 1 if xv >= .4 else (-1 if xv <= -.4 else cur); lab[i] = cur
swi = [i for i in range(1, 161) if lab[i] != lab[i-1] and lab[i-1] != 0]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=[1, 3]))
xx = np.linspace(-1.6, 1.6, 400); ax[0].plot(xx, xx**4/4 - xx**2/2, 'k-', lw=1)
for s in (-.4, .4): ax[0].axvline(s, color='k', ls='--', lw=.6)
ax[0].set_xlim(-1.7, 1.7); ax[0].set_xlabel('Displacement $x$'); ax[0].set_ylabel('Potential $V(x)$')
ax[0].text(0.05, 0.93, '(a)', transform=ax[0].transAxes, va='top')
ax[1].axvspan(16, 143, facecolor='0.9', edgecolor='none', lw=0, zorder=0)
for s in (-.4, .4): ax[1].axhline(s, color='k', ls='--', lw=.6, zorder=1)
el = [i for i in swi if 32 <= i <= 147]
if el: ax[1].axvspan(el[0]-16, el[0]-4, facecolor='white', edgecolor='k', hatch='\\\\\\\\', lw=0.5, zorder=0.5,
                     label='Credit window (first eligible switch)')
for i in swi: ax[1].axvline(i, color='k', lw=1.1 if i in el else 0.7, ls='-' if i in el else ':', zorder=1.5)
ax[1].plot(np.arange(161), ys, 'o', ms=2.2, mfc='white', mec='k', mew=0.5, zorder=3, label='Noisy readings $y_i$')
ax[1].plot(np.arange(161), xs, 'k-', lw=0.9, zorder=2, label='Reference solution $x(t_i)$')
ax[1].set_xlim(0, 160); ax[1].set_ylim(-1.75, 1.95)
ax[1].set_xlabel('Sample index $i$  $(\\Delta t = 2\\pi/16\\omega)$'); ax[1].set_ylabel('Displacement $x$')
ax[1].text(0.012, 0.93, '(b)', transform=ax[1].transAxes, va='top', bbox=dict(facecolor='white', edgecolor='none', pad=1))
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, handlelength=1.6)
fig.tight_layout(); fig.savefig(FIG / 'fig1_trajectory.pdf'); plt.close(fig)
print('fig1 switches', swi, 'eligible', el)

# Fig. 2: per-setting recall and uncredited rate
lab_reg = {k: ('C' if o['frac_chaotic'] == 1 else ('I' if o['frac_no_long_switch'] == 1 else 'P')) for k, o in reg.items()}
fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True)
xpos = np.arange(9)
for j, (rule, lb) in enumerate((('gru_tuned', 'GRU, tuned'), ('physics_tuned', 'Direct ensemble, tuned'))):
    st = res['metrics'][rule]['settings']
    ax[0].bar(xpos + (j-.5)*.38, [100*st[i]['recall'] for i in ids], .38, label=lb, **BAR[rule])
    ax[1].bar(xpos + (j-.5)*.38, [st[i]['uncredited_per100'] for i in ids], .38, **BAR[rule])
ax[0].set_ylim(80, 100); ax[0].set_ylabel('Timely recall (%)')
ax[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, handlelength=1.4)
ax[1].axhline(4, color='k', ls=':', lw=.8); ax[1].set_ylim(0, 5.6); ax[1].set_ylabel('Uncredited alerts\nper 100 periods')
for a in ax: a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax[1].set_xticks(xpos, [f'{i+1}\n{lab_reg[s]}' for i, s in enumerate(ids)])
ax[1].set_xlabel('Setting and long-run regime')
fig.tight_layout(); fig.subplots_adjust(hspace=0.08); fig.savefig(FIG / 'fig2_per_setting.pdf'); plt.close(fig)

# Fig. 3: threshold sweep on test data (diagnostic)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for rule, lb in (('gru_tuned', 'GRU'), ('physics_tuned', 'Direct ensemble')):
    p = np.array(rs['sweep'][rule]); m = (p[:, 0] >= p[np.argmax(p[:, 1]), 0]) & (p[:, 3] <= 6)
    ax.plot(p[m, 3], 100*p[m, 1]/p[m, 2], lw=1, label=lb + ', threshold scan', **LINE[rule])
    mm = res['metrics'][rule]; ax.plot(mm['uncredited_per100'], 100*mm['recall'], ls='none', ms=8, zorder=3,
                                       label=lb + ', calibrated threshold', **MARK[rule])
ax.set_xlabel('Uncredited alerts per 100 drive periods'); ax.set_ylabel('Timely recall (%)'); ax.set_ylim(80, 100); ax.set_xlim(0, 3.5)
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5)); ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
ax.legend(loc='lower right', handlelength=2.0, fontsize=7, borderaxespad=0.4); fig.tight_layout(); fig.savefig(FIG / 'fig3_tradeoff.pdf'); plt.close(fig)

# Fig. 4: lead histograms of credited warnings
fig, ax = plt.subplots(figsize=(3.4, 2.4))
L = np.arange(17)
for j, (rule, lb) in enumerate((('gru_tuned', 'GRU, tuned'), ('physics_tuned', 'Direct ensemble, tuned'))):
    h = np.array(rs['lead_hist'][rule]); ax.bar(L[4:] + (j-.5)*.4, h[4:], .4, label=f'{lb} ($n={h.sum()}$)', **BAR[rule])
ax.set_xlabel('Lead of credited warning (samples)'); ax.set_ylabel('Count'); ax.set_xticks(range(4, 17))
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xlim(3.4, 16.6); ax.set_ylim(0, 780)
ax.legend(loc='upper left', handlelength=1.4); fig.tight_layout(); fig.savefig(FIG / 'fig4_leads.pdf'); plt.close(fig)
