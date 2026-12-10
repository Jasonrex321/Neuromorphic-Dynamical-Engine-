"""Step 2: generate new trajectories and score the frozen rules once."""
import sys, json, hashlib, platform
from pathlib import Path
HERE = Path(__file__).resolve().parent
EVO = Path(sys.argv[1]).resolve()
sys.path.append(str(EVO))
import numpy as np, torch, scipy, numba
torch.set_num_threads(1)
from build_data import F, build_row
from search_gru import archived_models, probability, unpack, score, metric, policy_prediction

if (HERE / 'results.json').exists():
    raise SystemExit('results.json exists; this test is meant to run once')
protocol = json.loads((HERE / 'protocol.json').read_text())
rows = protocol['trajectories']
raw = {r['id']: F.generate(r, check=True) for r in rows}
parts = [build_row(r, 'confirm', raw[r['id']])[0] for r in rows]
rec = {k: np.concatenate([g[k] for g in parts]) for k in parts[0]}
gm = {n: np.mean([probability(m, rec, f, 3) for m in archived_models(a)], axis=0)
      for n, a, f in (('spf', 'central_gru', 'spf'), ('cheb', 'cheb_stt_gru', 'cheb'))}
pol = json.loads((EVO / 'evidence/frozen_selection.json').read_text())['policies']['conditional_de']
blend, dispatch = policy_prediction(pol['values'][:4], gm['spf'], gm['cheb'], unpack(rec['margin'], rec), rec['available'])
scores = {'gru': gm['spf'], 'physics': unpack(rec['physics64'], rec), 'blend': blend}
counts, table = {}, {}
for n, r in protocol['rules'].items():
    c, l = score(scores[r['score']], rec, r['threshold'], r['gap'], r['persistence'])
    counts[n] = c
    m = metric(c, l)
    per = {g: metric(*score(scores[r['score']], rec, r['threshold'], r['gap'], r['persistence'], rec['groups'] == g))
           for g in np.unique(rec['groups'])}
    table[n] = m | dict(settings_under_cap=sum(x['uncredited_per100'] <= 5 for x in per.values()), settings=per)

rng = np.random.default_rng(20261205)
idx = np.concatenate([rng.choice(i, (10000, len(i))) for g in np.unique(rec['groups'])
                      for i in [np.flatnonzero(rec['groups'] == g)]], axis=1)
def paired(a, b):
    A, B = counts[a][idx].sum(1), counts[b][idx].sum(1)
    d = 100 * (A[:, 0] / A[:, 1] - B[:, 0] / B[:, 1])
    u = 1600 * (A[:, 2] / A[:, 4] - B[:, 2] / B[:, 4])
    sa, sb = counts[a].sum(0), counts[b].sum(0)
    return dict(recall_pp=100 * float(sa[0] / sa[1] - sb[0] / sb[1]), recall_pp_ci=np.quantile(d, [.025, .975]).tolist(),
                uncredited_per100=float(1600 * (sa[2] / sa[4] - sb[2] / sb[4])), uncredited_per100_ci=np.quantile(u, [.025, .975]).tolist())
pairs = {f'{a} - {b}': paired(a, b) for a, b in (('gru_tuned', 'physics_tuned'), ('physics_tuned', 'physics_published'),
         ('gru_tuned', 'gru_original'), ('deck_single_forecast', 'physics_tuned'), ('deck_chebyshev', 'deck_single_forecast'))}

matched = {}
for n in ('physics_tuned', 'gru_tuned'):
    r = protocol['rules'][n]; v = scores[r['score']][rec['available']]
    ts = np.unique(np.r_[np.quantile(v, np.linspace(.05, 1, 600)), v if r['score'] == 'physics' else []])
    sweep = [metric(*score(scores[r['score']], rec, float(t), r['gap'], r['persistence'])) for t in ts]
    matched[n] = {}
    for cap in (2, 2.5, 3, 4):
        ok = [m for m in sweep if m['uncredited_per100'] <= cap]
        best = max(ok, key=lambda m: m['hits']) if ok else None
        matched[n][str(cap)] = best and {k: best[k] for k in ('hits', 'events', 'uncredited_per100')}
out = dict(protocol_sha256=hashlib.sha256((HERE / 'protocol.json').read_bytes()).hexdigest(),
           versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, numba=numba.__version__),
           trajectories=len(rec['available']), metrics=table, paired=pairs, matched_rate_diagnostic=matched, chebyshev_dispatch=dispatch)
(HERE / 'results.json').write_text(json.dumps(out, indent=2) + '\n')
(HERE / 'truth_checks.json').write_text(json.dumps({k: v[-1] for k, v in raw.items()}, indent=2) + '\n')
np.savez_compressed(HERE / 'scores.npz', groups=rec['groups'], available=rec['available'], switch=rec['switch'], leads=rec['leads'],
                    **{f'p_{k}': v for k, v in scores.items()}, **{f'counts_{k}': v for k, v in counts.items()})
for n, m in table.items():
    print(f"{n:22s} {m['hits']}/{m['events']} recall {100*m['recall']:.2f}% uncred/100 {m['uncredited_per100']:.3f} lead {m['median_lead']} under cap {m['settings_under_cap']}/9 periods {m['exposure_periods']}")
for k, v in pairs.items():
    print(k, 'recall', round(v['recall_pp'], 2), np.round(v['recall_pp_ci'], 2), 'alerts', round(v['uncredited_per100'], 3), np.round(v['uncredited_per100_ci'], 3))
print(json.dumps(matched))
# Mathematica cases: first trajectory with the most switches per setting
cases = []
for row in rows:
    init, truth = raw[row['id']][0], raw[row['id']][1]
    core = F.base.well_history(truth[..., 0])
    sw = [[i for i in range(1, 161) if core[j, i] != core[j, i-1] and core[j, i-1] != 0] for j in range(len(core))]
    k = max(range(len(sw)), key=lambda j: len(sw[j]))
    cases.append((list(row['config']), init[k].tolist(), sw[k], float(truth[k, -1, 0])))
def wl(v): return '{' + ','.join(wl(a) for a in v) + '}' if isinstance(v, (list, tuple)) else (str(v) if isinstance(v, int) else format(v, '.17f'))
(HERE / 'mathematica_cases.wl').write_text(wl([list(c) for c in cases]) + '\n')
