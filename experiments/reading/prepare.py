"""Make text-only Phase M questions. Never edit Phase L or its inputs."""
from pathlib import Path
import hashlib
import json
import re

SRC = Path('tmp/phase-l')
OUT = Path('tmp/phase-m')
MARK = r'[-⸗¬\u00ad]'


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1)+'\n')


def key(kind, state):
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:20]
    return kind+'-'+digest


def source(folder):
    trace = read(folder/'trace.json')
    units = read(folder/'units.json')
    flags = read(folder/'l3-eligibility.json')
    rows, runs = {}, []
    for unit in units:
        run = []
        for l in unit['lines']:
            i = l['id']
            row = trace['lines'][i]
            assert row['text'] == l['text'] and l['translate'] == flags[str(i)]['prose']
            if not l['translate']:
                run = []
                continue
            if not run:
                run = []
                runs.append(run)
            run.append(i)
            rows[i] = dict(id=i, box=row['box'], unit=unit['unit'], text=row['text'].strip().replace('ſ','s'),
                           raw=row['raw'], review=l['review'])
    if len(rows) != sum(f['prose'] for f in flags.values()):
        raise ValueError('L3 coverage mismatch')
    return rows, runs


def boundary(a, b):
    """Return obvious wraps directly; send semantic alternatives to the classifier."""
    if re.search(r'\d[-–—]$', a) and b[:1].isdigit():
        return 'space'
    if re.search(r'[a-zäöüß]'+MARK+'$', a, re.I) and re.match(r'[a-zäöüß]', b):
        if re.match(r'(?:und|oder|bzw|wie)\b', b):
            return 'space'
        return 'fuse'
    if re.search(r'(?:Nr|Abb|Fig|ca|Gr|bzw|Fr|Str|b|u)\.$', a, re.I) and re.match(r'\d', b):
        return 'space'
    if (re.search(r'[.!?:;¬⸗\-]$', a) or re.match(r'(?:Nr|Abb|Fig)\.?\s*\d', b) or
            (len(a) < 42 and b[:1].isupper())):
        return 'ask'
    return 'space'


def queue(rows, runs):
    requests, edges, numbers = {}, [], {}
    def ctx(ids, end=False):
        text = ' '.join(rows[i]['text'] for i in ids)
        return text[-165:] if end else text[:165]
    def add(a, b, action, skip=0):
        edge = dict(left=a[-1], right=b[0], action=action, skipped=skip)
        if action == 'ask':
            state = dict(left=ctx(a[-4:], True), right=ctx(b[:4]), cross_unit=rows[a[-1]]['unit'] != rows[b[0]]['unit'])
            edge['key'] = key('join', state)
            requests[edge['key']] = state
        edges.append(edge)
    for pos, run in enumerate(runs):
        for j, i in enumerate(run):
            l = rows[i]
            if 'digits' in l['review']:
                state = dict(before=ctx(run[max(0,j-2):j], True), after=ctx(run[j+1:j+3]), **l['raw'])
                numbers[i] = key('number', state)
                requests[numbers[i]] = state
            if j:
                add(run[:j], run[j:], boundary(rows[run[j-1]]['text'], l['text']))
        tail = rows[run[-1]]['text']
        for skip, nxt in enumerate(runs[pos+1:pos+9]):
            if rows[run[-1]]['unit'] == rows[nxt[0]]['unit']:
                break  # never join across withheld material
            head = rows[nxt[0]]['text']
            if not skip:
                if re.search(r'[.!?]$', tail) and not re.fullmatch(r'Nr\. ?\d+\.', tail):
                    continue
            elif not (head[:1].islower() and (re.search(MARK+'$', tail) or
                    (skip <= 2 and not re.search(r'[.!?:]$', tail)))):
                continue
            add(run, nxt, 'ask', skip)
    return requests, dict(edges=edges, numbers=numbers)


def write_queue(dest, requests):
    # Keep each file within Code Mode's read limit.
    dest.mkdir(exist_ok=True, parents=True)
    for old in dest.glob('part*.json'):
        old.unlink()
    items = list(requests.items())
    for start in range(0, len(items), 32):
        save(dest/f'part{start//32:03}.json', dict(items[start:start+32]))
    print(dest, len(requests))


if __name__ == '__main__':
    requests = {}
    for folder in sorted(SRC.glob('page*/units.json')):
        page = OUT/folder.parent.name
        page.mkdir(exist_ok=True, parents=True)
        rows, runs = source(folder.parent)
        jobs, plan = queue(rows, runs)
        requests.update(jobs)
        save(page/'plan.json', dict(rows=rows, runs=runs, **plan))
    write_queue(OUT/'links', requests)
