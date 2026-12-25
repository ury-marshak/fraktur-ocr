"""Attach experimental eligibility to the Phase K review without editing OCR."""
import argparse
import json
from pathlib import Path

from .blocks import blocks, decide, needs_review


def annotate(folder):
    page = json.loads((folder/'trace.json').read_text())
    geo = json.loads((folder/'geometry.json').read_text())
    decisions = json.loads((folder/'decisions.json').read_text())
    flags = {}
    for key, rows, _ in blocks(page):
        if needs_review(rows) and key not in decisions:
            raise ValueError(f'Missing decision: {key}')
        for row, flag in zip(rows, decide(rows, decisions.get(key)), strict=True):
            flags[row['id']] = dict(block=key, **flag)
    held = [l['box'] for l in page['lines'] if not flags[l['id']]['replace']]
    for region in geo['regions']:
        left, top, right, bottom = region['box']
        region['exclusions'] = [box for box in held if box[0] < right and box[2] > left
                                and box[1] < bottom and box[3] > top]
        for row in region['lines']:
            assert page['lines'][row['id']]['box'] == row['box']
            row['flags'] = flags[row['id']]
    geo['counts'] = {k: sum(f[k] for f in flags.values()) for k in ('search','prose','replace')}
    (folder/'eligibility.json').write_text(json.dumps(flags, indent=2))
    (folder/'search.txt').write_text(''.join(l['text']+'\n' for l in page['lines'] if flags[l['id']]['search']))
    return geo


def build(root, baseline):
    pages = {}
    summary = ['page\tbefore\tafter\tbefore_conflicts\tafter_conflicts\tsearch\tprose\treplace']
    for path in sorted(root.glob('page*/trace.json')):
        key = path.parent.name
        page = annotate(path.parent)
        old = json.loads((baseline/key/'trace.json').read_text())
        assert page['sha256'] == old['source_sha256']
        pages[key] = page
        lines = [l for r in page['regions'] for l in r['lines']]
        summary.append('\t'.join(map(str, [key, len(old['lines']), len(lines), len(old['conflict_ids']),
                                         sum(l['conflict'] for l in lines), *page['counts'].values()])))
    if not pages:
        raise ValueError('No traces')
    print('\n'.join(summary))
    totals = [sum(map(int, field)) for field in list(zip(*(s.split('\t') for s in summary[1:])))[1:]]
    print('total', *totals)
    (root/'summary.tsv').write_text('\n'.join(summary)+'\n')
    template = (Path(__file__).parent.parent/'geometry'/'viewer.html').read_text()
    payload = json.dumps(pages, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    (root/'quality.html').write_text(template.replace('/*PAGES*/', payload))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('tmp/phase-l'))
    p.add_argument('--baseline', type=Path, default=Path('tmp/phase-k'))
    args = p.parse_args()
    build(args.root, args.baseline)
