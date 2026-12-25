"""Phase L: form short blocks, record paired evidence and keep all OCR intact."""
import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re

from rapidfuzz.distance import Levenshtein


def evidence(line):
    a, b = (line['normalized'][key] for key in ('german_print', 'eynollah'))
    gp, ey = (line['ctc'][key]['mean_entropy_bits'] for key in ('german_print', 'eynollah'))
    similarity = Levenshtein.normalized_similarity(a, b) if a and b else 0
    numeric = re.findall(r'\d+', a) != re.findall(r'\d+', b)
    letters = sum(c.isalpha() for c in b)
    strong = similarity >= .80 and gp < .085 and ey < .12 and letters >= 3
    return dict(similarity=round(similarity, 4), gp=round(gp, 4), ey=round(ey, 4),
                letters=letters, numeric=numeric, strong=strong)


def blocks(page):
    for region, run in groupby(page['lines'], key=lambda row: row['region']):
        lines = list(run)
        count = (len(lines)+11)//12
        for i in range(count):
            rows = lines[i*len(lines)//count:(i+1)*len(lines)//count]
            readings = [list(l['normalized'][key] for key in ('german_print', 'eynollah')) for l in rows]
            digest = hashlib.sha256(json.dumps(readings).encode()).hexdigest()[:16]
            key = f"{Path(page['source']).stem}-{rows[0]['id']}-{digest}"
            yield key, rows, readings


def needs_review(rows):
    # No semantic guess on isolated lines. Skip fully agreed low-entropy prose.
    return len(rows) >= 3 and not all(not l['conflict'] and evidence(l)['strong'] for l in rows)


def decide(rows, decision=None):
    signals = [evidence(l) for l in rows]
    n = len(rows)
    fraction = sum(s['strong'] for s in signals)/n
    if needs_review(rows):
        semantic = decision['choice'] if decision else 'pending'
        printed = semantic == 'printed' and decision['probabilities']['printed'] >= .9
    else:
        semantic = 'short' if n < 3 else 'consensus'
        printed = semantic == 'consensus'
    for l, s in zip(rows, signals):
        b = l['normalized']['eynollah']
        # A noisy neighborhood must not veto independently agreed references.
        exact = not l['conflict'] and s['gp'] < .12 and sum(c.isalnum() for c in b) >= 2
        search = exact or s['strong'] or (printed and s['similarity'] >= .55 and s['gp'] < .12 and s['letters'] >= 3)
        prose = search and printed and fraction >= .6 and not s['numeric'] and s['letters'] >= 3
        yield dict(**s, semantic=semantic, search=search, prose=prose,
                   replace=prose and fraction >= .8 and s['strong'] and s['letters'] >= 5)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('tmp/phase-l'))
    args = p.parse_args()
    for path in sorted(args.root.glob('page*/trace.json')):
        page = json.loads(path.read_text())
        queue = {key: readings for key, rows, readings in blocks(page) if needs_review(rows)}
        (path.parent/'queue.json').write_text(json.dumps(queue, ensure_ascii=False))
        print(path.parent.name, len(queue))
