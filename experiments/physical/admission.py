"""Offline physical audit. Run as module; Code Mode fills the missing decisions."""
import csv, json, sys
from collections import Counter
from pathlib import Path
from experiments.quality.units import ask, classify_unit, units, windows
from experiments.recovery.budget import plan, neighbors

ROOT = Path('tmp/physical')
OUT = ROOT/'admission'
CORPUS = Path('tmp/corpus60')


def save(path, obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def pages(split):
    if split == 'validation':
        assert (OUT/'freeze.json').exists()
    rows = {Path(r['file']).name: (str(i), r) for i,r in enumerate(csv.DictReader((CORPUS/'manifest.tsv').open(),delimiter='\t'),1) if r['split']==split}
    folder = ROOT/split
    for line in (folder/'manifest.jsonl').read_text().splitlines(keepends=True):
        if not line.endswith('\n'): continue
        receipt = json.loads(line)
        if receipt['status'] != 'done': continue
        idx, row = rows.pop(Path(receipt['source']).name)
        assert receipt['source_sha256'] == row['sha256']
        yield idx,row,folder/receipt['directory']/'lines.json'


def run(split):
    OUT.mkdir(exist_ok=True)
    decisions = {}
    for path in OUT.glob('answers-*.json'):
        decisions.update(json.loads(path.read_text()))
    queue, summary = {}, {}
    for idx,meta,path in pages(split):
        result = OUT/f'{idx}.json'
        if not result.exists():
            page = json.loads(path.read_text())
            groups = units(page)
            pending = {k:s for g in groups for k,r,s in windows(g) if ask(r) and k not in decisions}
            if pending:
                queue.update(pending)
                continue
            flags = {str(r['id']):dict(s,unit=g[0]['id']) for g in groups for r,s in zip(g,classify_unit(g,decisions),strict=True)}
            lines = page['lines']
            assert len(flags)==len(lines)
            q = plan(lines,flags,[],0)
            admitted = [l for l in lines if flags[str(l['id'])]['prose']]
            for l in lines:
                s = flags[str(l['id'])]
                s.update(broad=l['id'] in q['broad'], narrow=l['id'] in q['narrow'],
                         near=[] if s['prose'] else [n['id'] for n in neighbors(l['box'],admitted) if n])
            save(result,flags)
        else:
            flags=json.loads(result.read_text())
        summary[idx]=dict(lines=len(flags),held=sum(not s['prose'] for s in flags.values()),
                          union=sum(s['broad'] or s['narrow'] for s in flags.values()),
                          **{k:sum(s[k] for s in flags.values()) for k in ('prose','replace','broad','narrow')})
    jobs, shard, size = [], {}, 0
    for k,v in queue.items():
        shard[k]=v
        size += len(json.dumps(v,ensure_ascii=False).encode())+32
        if size>32000 or len(shard)>=40:
            jobs.append(shard)
            shard,size={},0
    if shard: jobs.append(shard)
    for i,j in enumerate(jobs): save(OUT/f'queue-{i}.json',j)
    save(OUT/'pending.json',len(jobs))
    save(OUT/f'{split}.json',summary)
    print(split,len(summary),sum(map(Counter,summary.values()),Counter()),len(queue),'pending in',len(jobs),'shards')


if __name__=='__main__': run(sys.argv[1])
