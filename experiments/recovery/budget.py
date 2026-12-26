"""Physical-only second look. Dry run: no model calls or changes to admission."""
import argparse
import re
from collections import Counter
from pathlib import Path
from .prepare import L, M, OUT, read, save, neighbors


def rescue(row, flag, near):
    if flag['prose'] or not near:
        return False
    words = re.findall(r'[A-Za-zÄÖÜäöüßſ]{3,}', row['text'])
    long = flag['letters'] >= 20 and len(words) >= 3 and flag['similarity'] >= .70
    short = flag['letters'] >= 4 and flag['similarity'] >= .75 and flag['gp'] < .12
    ref = re.search(r'\b(?:Fig|Abb|Nr)\.\s*\d', row['text']) and flag['similarity'] >= .60
    return bool(long or short or (ref and flag['printed'] >= .75))


def priority(left, right):
    """Local queue ordering, not an instruction to merge."""
    a, b = left.rstrip(), right.lstrip()
    if not a or not b or re.match(r'^(?:Nr|Abb|Fig)\.?\s*\d', b) or re.fullmatch(r'[\W\d]+', b):
        return 0
    if a.endswith(('⸗','¬','-')) and b[0].islower():
        return 4
    if b[0].islower() and not a.endswith(('.', '?', '!')):
        return 3
    if a.endswith((',', ';')) or b[0].islower():
        return 2
    if not a.endswith(('.', '?', '!', ':')) and len(a.split()) >= 4:
        return 1
    return 0


def shortlist(pairs, cap):
    if cap < 0:
        raise ValueError('Negative call limit')
    ranked = [(priority(a['text'], b['text']), i) for i,(a,b) in enumerate(pairs)]
    return [i for rank,i in sorted(ranked,key=lambda r:-r[0]) if rank][:cap]


def plan(lines, flags, passages, cap):
    admitted = [l for l in lines if flags[str(l['id'])]['prose']]
    broad, narrow = [], []
    for row in lines:
        i = row['id']
        s = flags[str(i)]
        if s['prose']:
            continue
        if s['letters'] >= 3 and s['similarity'] >= .55 and s['gp'] < .16:
            broad.append(i)
        near = [l for l in neighbors(row['box'], admitted) if l]
        if rescue(row,s,near):
            narrow.append(i)
    pairs = list(zip(passages,passages[1:]))
    selected = shortlist(pairs,cap)
    return dict(broad=broad, narrow=narrow, pairs=[(pairs[i][0]['lines'][-1],pairs[i][1]['lines'][0]) for i in selected])


def replay(cap):
    pages, totals = {}, Counter()
    ledger = read(Path(__file__).with_name('review.json'))
    for f in sorted(L.glob('page*/trace.json')):
        page = f.parent.name
        q = plan(read(f)['lines'],read(f.parent/'l3-eligibility.json'),read(M/page/'reading.json')['passages'],cap)
        # Only now compare the frozen shortlist against old votes and visual review.
        audit = read(OUT/page/'audit.json')
        labels = {i for i,decision in ledger.get(page[-2:],{}).get('audit',{}).items() if decision=='recover'}
        for kind in ('broad','narrow'):
            totals[kind] += len(q[kind])
            totals[kind+'_known'] += sum(str(i) in labels for i in q[kind])
        for p in audit['pairs']:
            selected = (p['left'],p['right']) in q['pairs']
            totals['all'] += 1
            totals['sent'] += selected
            for name,match in [('positive',p['choice']=='continue'),('high',p['score']>=.9)]:
                totals[name] += match
                totals[name+'_kept'] += match and selected
        pages[page] = q
        print(page,q['broad'],q['narrow'],len(q['pairs']))
    print(cap,totals)
    save(OUT/f'budget-{cap}.json',dict(totals=totals,pages=pages))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cap',type=int,default=4)
    replay(parser.parse_args().cap)
