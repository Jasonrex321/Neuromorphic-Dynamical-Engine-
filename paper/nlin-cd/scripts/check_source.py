"""Check .tex/.bib sources for non-ASCII characters, local paths, cite keys missing from the .bib,
unused .bib entries, and abstract length. Usage: python check_source.py main.tex references.bib"""
import re, sys
tex, bib = (open(p, encoding='utf-8').read() for p in sys.argv[1:3])
ok = True
for name, text in zip(sys.argv[1:3], (tex, bib)):
    for n, line in enumerate(text.splitlines(), 1):
        bad = [c for c in line if ord(c) > 126 or (ord(c) < 32 and c != '\t')]
        if bad: ok = False; print(f'{name}:{n}: non-ASCII {bad!r}')
for pat in (r'[A-Za-z]:\\\\', r'/Users/', r'/home/', r'/mnt/'):
    if re.search(pat, tex): ok = False; print('local path pattern', pat)
cited = {k.strip() for g in re.findall(r'\\cite\{([^}]*)\}', tex) for k in g.split(',')}
keys = set(re.findall(r'@\w+\{([^,]+),', bib))
if cited - keys: ok = False; print('missing in bib:', cited - keys)
if keys - cited: print('unused bib entries:', keys - cited)
ab = re.search(r'\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}', tex, re.S).group(1)
print('abstract characters (source):', len(ab)); ok &= len(ab) < 1920
print('OK' if ok else 'PROBLEMS FOUND')
