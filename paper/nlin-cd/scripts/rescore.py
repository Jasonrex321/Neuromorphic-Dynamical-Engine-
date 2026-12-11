"""Rescore the archived fairness-test scores (scores.npz) without PyTorch.
The alert logic re-implements episode_counts() in experiments/duffing/evolution/search_gru.py.
Checks that the frozen rules reproduce the archived per-trajectory counts exactly, then writes
data/rescore.json with lead histograms, threshold sweeps, and post hoc regime-group comparisons.
Usage: python rescore.py FAIRNESS_TEST_DIR REGIMES_JSON OUT_JSON"""
import sys, json
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); reg = json.load(open(sys.argv[2]))
S = np.load(D / 'scores.npz'); proto = json.load(open(D / 'protocol.json'))
TICKS = 161; FIRST, STOP = 16, 144
FULL = (np.arange(TICKS) - 16 >= FIRST) & (np.arange(TICKS) - 4 < STOP)

def episodes(scores, available, leads, switch, thr, gap, pers):
    counts = np.zeros((len(scores), 6), np.int64); lc = np.zeros(17, np.int64)
    for r in range(len(scores)):
        used = np.zeros(TICKS, bool); counts[r, 1] = np.count_nonzero(switch[r, FULL]); counts[r, 4] = scores.shape[1]
        active, consec = False, 0
        for j in range(scores.shape[1]):
            if not available[r, j]:
                active, consec = False, 0; continue
            counts[r, 5] += 1; val = scores[r, j]
            if active and val < thr - gap: active, consec = False, 0
            if active: continue
            consec = consec + 1 if val >= thr else 0
            if consec < pers: continue
            active = True; counts[r, 3] += 1; lead = leads[r, j]; tick = j + 16 + lead
            if 4 <= lead <= 16 and not used[tick]:
                used[tick] = True
                if FULL[tick]: counts[r, 0] += 1; lc[lead] += 1
            else: counts[r, 2] += 1
    return counts, lc

av, ld, sw, grp = S['available'], S['leads'], S['switch'], S['groups']
score = {'gru': S['p_gru'], 'physics': S['p_physics'], 'blend': S['p_blend']}
out = {'reproduced': {}, 'lead_hist': {}, 'sweep': {}, 'groups': {}}
C = {}
for name, r in proto['rules'].items():
    c, lc = episodes(score[r['score']], av, ld, sw, r['threshold'], r['gap'], r['persistence'])
    out['reproduced'][name] = bool(np.array_equal(c, S['counts_' + name])); out['lead_hist'][name] = lc.tolist(); C[name] = c
print('reproduced', out['reproduced'])
for name in ('gru_tuned', 'physics_tuned'):
    r = proto['rules'][name]; v = score[r['score']][av]
    ts = np.unique(np.quantile(v, np.linspace(.30, 1, 141)))
    pts = []
    for t in ts:
        c, _ = episodes(score[r['score']], av, ld, sw, float(t), r['gap'], r['persistence']); s = c.sum(0)
        pts.append([float(t), int(s[0]), int(s[1]), 1600 * s[2] / s[4]])
    out['sweep'][name] = pts
# post hoc grouping by long-run regime (from regimes.json)
def gname(o):
    if o['frac_chaotic'] == 1.0: return 'chaotic'
    if o['frac_no_long_switch'] == 1.0: return 'in_well_attractor'
    return 'cross_well_periodic'
groups = {k: gname(o) for k, o in reg.items()}
rng = np.random.default_rng(20261205)
idx = np.concatenate([rng.choice(i, (10000, len(i))) for g in np.unique(grp) for i in [np.flatnonzero(grp == g)]], axis=1)
for gn in sorted(set(groups.values())):
    mask = np.isin(grp, [k for k, v in groups.items() if v == gn])
    keep = mask[idx]
    def tot(c):
        cc = c[idx] * keep[..., None]; return cc.sum(1)
    A, B = tot(C['gru_tuned']), tot(C['physics_tuned'])
    d = 100 * (A[:, 0] / A[:, 1] - B[:, 0] / B[:, 1]); u = 1600 * (A[:, 2] / A[:, 4] - B[:, 2] / B[:, 4])
    sa, sb = C['gru_tuned'][mask].sum(0), C['physics_tuned'][mask].sum(0)
    out['groups'][gn] = dict(settings=[k for k, v in groups.items() if v == gn],
        gru=[int(sa[0]), int(sa[1]), 1600 * sa[2] / sa[4]], physics=[int(sb[0]), int(sb[1]), 1600 * sb[2] / sb[4]],
        recall_pp=100 * (sa[0] / sa[1] - sb[0] / sb[1]), recall_ci=np.quantile(d, [.025, .975]).tolist(),
        uncred=1600 * (sa[2] / sa[4] - sb[2] / sb[4]), uncred_ci=np.quantile(u, [.025, .975]).tolist())
    print(gn, out['groups'][gn])
json.dump(out, open(sys.argv[3], 'w'), indent=1)
