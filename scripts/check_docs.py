"""Validate repository documentation and the curated reference catalog (stdlib only)."""
from pathlib import Path
import csv
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    'README.md', 'ROADMAP.md', 'CONTRIBUTING.md', 'LICENSE',
    'QT_KOOPMAN_PHASE0.md', 'BIOLOGICAL_DYNAMICS_PHASE0.md',
    'PRIOR_ART_PHASE0.md', 'PHASE1_SPECIFICATION.md',
    'docs/literature/PHASE0_READING_GUIDE.md',
    'docs/literature/phase0_papers.csv',
    'docs/literature/phase0_references.bib', 'docs/literature/phase0_papers.ris',
]
errors = [f'Missing required file: {name}' for name in REQUIRED if not (ROOT / name).is_file()]
for file in ROOT.rglob('*.md'):
    if '.git' in file.parts:
        continue
    content = file.read_text(encoding='utf-8')
    content = re.sub(r'```.*?```', '', content, flags=re.S)
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', content):
        target = target.strip('<>')
        if re.match(r'^[a-zA-Z][\w+.-]*:', target) or target.startswith('#'):
            continue
        path = unquote(target.split('#', 1)[0])
        if path and not (file.parent / path).exists():
            errors.append(f'{file.relative_to(ROOT)}: broken local link {target}')

catalog = ROOT / 'docs/literature/phase0_papers.csv'
if catalog.exists():
    with catalog.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 60:
        errors.append(f'Expected 60 literature records, got {len(rows)}; update checks deliberately if expanding.')
    for field in ['id', 'citation_key']:
        values = [row.get(field, '') for row in rows]
        if not all(values) or len(values) != len(set(values)):
            errors.append(f'Empty or duplicate {field} in catalog')
    sources = [row.get('doi') or row.get('url', '') for row in rows]
    if not all(sources) or len(sources) != len(set(sources)):
        errors.append('Missing or duplicate source identifiers in catalog')
    for row in rows:
        if not all(row.get(f) for f in ['title', 'year', 'relevance', 'caution', 'screening']):
            errors.append(f'{row.get("id")}: incomplete literature record')
        if row.get('group') == 'Higher-order' and row.get('priority') != 'Background (deferred)':
            errors.append(f'{row.get("id")}: higher-order reading must remain deferred background')
    ris = ROOT / 'docs/literature/phase0_papers.ris'
    bib = ROOT / 'docs/literature/phase0_references.bib'
    if ris.exists() and len(re.findall(r'^TY  - ', ris.read_text(encoding='utf-8'), re.M)) != len(rows):
        errors.append('RIS/catalog count mismatch')
    if bib.exists() and len(re.findall(r'^@\w+\{', bib.read_text(encoding='utf-8'), re.M)) != len(rows):
        errors.append('BibTeX/catalog count mismatch')
    if bib.exists():
        keys = set(re.findall(r'^@\w+\{([^,]+),', bib.read_text(encoding='utf-8'), re.M))
        if keys != {row['citation_key'] for row in rows}:
            errors.append('BibTeX/catalog citation-key mismatch')

if errors:
    print('\n'.join(errors), file=sys.stderr)
    raise SystemExit(1)
print('Documentation links and 60-reference catalog verified.')
