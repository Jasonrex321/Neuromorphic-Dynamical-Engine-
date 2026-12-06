"""Step 1: freeze both alert rules and the test design. Generates no test data."""
import sys, json, hashlib, datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
EVO = Path(sys.argv[1]).resolve()
sys.path.append(str(EVO))
import numpy as np, torch
torch.set_num_threads(1)
from build_data import OUT, ARCHIVE
from search_gru import load, archived_models, probability, unpack, calibrate, score, metric

cal = load('calibrate')
models = archived_models('central_gru')
p = {'gru': np.mean([probability(m, cal, 'spf', 3) for m in models], axis=0),
     'physics': unpack(cal['physics64'], cal)}
frozen = json.loads((OUT / 'frozen_selection.json').read_text())
pol = frozen['policies']['conditional_de']
rules = {}
def add(name, source, thr, gap, pers, note):
    rules[name] = dict(score=source, threshold=float(thr), gap=float(gap), persistence=int(pers), note=note)
# primary pair: gap/persistence chosen earlier on the select splits from one shared 21-point grid
add('physics_tuned', 'physics', calibrate(p['physics'], cal, .2, 3), .2, 3, 'primary')
add('gru_tuned', 'gru', calibrate(p['gru'], cal, .1, 3), .1, 3, 'primary')
add('physics_published', 'physics', frozen['thresholds']['physics64'], 0, 1, 'secondary, as published')
add('gru_original', 'gru', frozen['thresholds']['archived_spf'], 0, 1, 'secondary, as published')
add('deck_single_forecast', 'gru', pol['threshold'], pol['values'][4], pol['persistence'], 'secondary, slide 10 744 row')
add('deck_chebyshev', 'blend', pol['threshold'], pol['values'][4], pol['persistence'], 'secondary, slide 10 746 row, unchanged')
for n in ('physics_tuned', 'gru_tuned'):
    r = rules[n]; m = metric(*score(p[r['score']], cal, r['threshold'], r['gap'], r['persistence']))
    r['calibration'] = {k: m[k] for k in ('hits', 'events', 'uncredited_per100')}
settings = [(.172,.291,1.216),(.233,.340,1.109),(.198,.251,1.274),(.223,.304,1.313),(.184,.222,1.197),
            (.203,.285,1.377),(.238,.287,1.187),(.188,.345,1.145),(.213,.293,1.153)]
protocol = dict(
    frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    question='With the same kind of tuned alert rule, does the single-forecast GRU differ from Direct Physics 64?',
    trajectories=[dict(id=f'fair_{i}', config=c, n=80, seed=913100+i) for i, c in enumerate(settings)],
    sensor_noise='nominal only (10% of training position standard deviation)',
    cap_uncredited_per_100_periods=5,
    primary='gru_tuned minus physics_tuned: timely recall (percentage points) and uncredited alerts per 100 drive periods',
    interval='95% percentile, 10000 paired trajectory bootstrap draws stratified by setting, seed 20261205',
    criteria=['Fewer false alerts for GRU only if the whole alert-rate interval is below 0',
              'More timely warnings for GRU only if the whole recall interval is above 0',
              'An interval containing 0 is reported as no clear difference, not as equivalence'],
    secondary=['Published rules rescored unchanged',
               'Diagnostic: with gap and persistence fixed, sweep test thresholds and compare recall at matched alert rates 2, 2.5, 3, 4'],
    limits=['The idea for this test came from a post hoc look at the earlier test set',
            'Same nine oscillator settings as the earlier confirmation, new seeds'],
    source_sha256={n: hashlib.sha256((EVO / n).read_bytes()).hexdigest() for n in ('build_data.py','search_gru.py','evidence/frozen_selection.json')},
    rules=rules)
(HERE / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
for n, r in rules.items():
    print(n, round(r['threshold'], 6), round(r['gap'], 5), r['persistence'], r.get('calibration', ''))
print(protocol['frozen_utc'], hashlib.sha256((HERE / 'protocol.json').read_bytes()).hexdigest())
