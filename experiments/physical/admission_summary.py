"""Audit counts; per-rule additions overlap. Freeze after development review."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib, json, sys
from pathlib import Path
from .admission import OUT, pages, save

HERE=Path(__file__).parent
RULES = [*HERE.glob('admission*.js'), HERE/'admission.py', HERE/'admission_visual.py',
         HERE.parent/'quality/units.py', HERE.parent/'quality/blocks.py',
         HERE.parent/'recovery/budget.py', HERE.parent/'recovery/prepare.py']


def summarize(split):
    hashes = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(RULES)}
    if split=='validation': assert json.loads((OUT/'freeze.json').read_text())['hashes']==hashes
    audit=json.loads((OUT/f'{split}-review.json').read_text())
    labels=json.loads((HERE/'admission_review.json').read_text())
    table=json.loads((OUT/f'{split}.json').read_text())
    assert len(table)==(40 if split=='development' else 20)
    by_category=defaultdict(Counter)
    windows=Counter()
    for idx,meta,_ in pages(split):
        by_category[meta['category']].update(table[idx],pages=1)
        flags=json.loads((OUT/f'{idx}.json').read_text())
        windows.update({s['block'] for s in flags.values() if s['semantic'] not in ('consensus','sparse')})
    summary=dict(pages=len(table),windows_unique=len(windows),**sum(map(Counter,table.values()),Counter()))
    counts=defaultdict(Counter)
    for key,v in audit.items():
        label=labels[key]
        for rule in ('broad','narrow'):
            if v[rule]:counts[rule][label]+=1
        counts[v['kind']][label]+=1
        if v['kind']!='proposal':
            counts['held_sample'][label]+=1
            by_category[v['category']].update({'sample_'+label:1})
    for k in ('broad','narrow','union'):
        assert sum(counts['proposal' if k=='union' else k].values())==summary.get(k,0)
    save(OUT/f'{split}-stats.json',dict(total=summary,categories=by_category,review=counts))
    print(summary,dict(counts))
    if '--freeze' in sys.argv:
        assert split=='development'
        with (OUT/'freeze.json').open('x') as f:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),hashes=hashes,
                           policy='Retain L3; compare broad and narrow for manual review only. No automatic admission.',
                           rubric='usable: meaningful print faithful apart from spacing; repair: substantive print but errors; fragment: isolated glyph or partial; nontext: graphic/no reference.'),f,indent=2)


if __name__=='__main__': summarize(sys.argv[1])
