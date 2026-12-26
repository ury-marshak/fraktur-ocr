"""Attach experimental eligibility to the Phase K review without editing OCR."""
import argparse
import json
from pathlib import Path

from .blocks import blocks, decide, needs_review


def legacy_flags(folder, page):
    decisions = json.loads((folder/'decisions.json').read_text())
    flags = {}
    for key, rows, _ in blocks(page):
        if needs_review(rows) and key not in decisions:
            raise ValueError(f'Missing decision: {key}')
        for row, flag in zip(rows, decide(rows, decisions.get(key)), strict=True):
            flags[row['id']] = dict(block=key, **flag)
    return flags


def annotate(folder, revised=False):
    from .units import annotate_units
    page = json.loads((folder/'trace.json').read_text())
    geo = json.loads((folder/'geometry.json').read_text())
    flags = legacy_flags(folder, page)
    if revised:
        flags = annotate_units(folder, page, flags)
    prefix = 'l3-' if revised else ''
    geo['revised'] = revised
    held = [l['box'] for l in page['lines'] if not flags[l['id']]['replace']]
    for region in geo['regions']:
        left, top, right, bottom = region['box']
        region['exclusions'] = [box for box in held if box[0] < right and box[2] > left
                                and box[1] < bottom and box[3] > top]
        for row in region['lines']:
            assert page['lines'][row['id']]['box'] == row['box']
            row['flags'] = flags[row['id']]
    geo['counts'] = {k: sum(f[k] for f in flags.values()) for k in ('search','prose','replace')}
    (folder/f'{prefix}eligibility.json').write_text(json.dumps(flags, indent=2))
    (folder/f'{prefix}search.txt').write_text(''.join(l['text']+'\n' for l in page['lines'] if flags[l['id']]['search']))
    return geo


def build(root, baseline, revised=False):
    prefix = 'l3-' if revised else ''
    pages = {}
    summary = ['page\tbefore\tafter\tbefore_conflicts\tafter_conflicts\tsearch\tprose\treplace']
    for path in sorted(root.glob('page*/trace.json')):
        key = path.parent.name
        page = annotate(path.parent, revised)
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
    (root/f'{prefix}summary.tsv').write_text('\n'.join(summary)+'\n')
    template = (Path(__file__).parent.parent/'geometry'/'viewer.html').read_text()
    template = template.replace('/*SCAN_CONTROLS*/', (Path(__file__).parents[1]/'scan_controls.js').read_text())
    payload = json.dumps(pages, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    (root/f'{prefix}quality.html').write_text(template.replace('/*PAGES*/', payload))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('tmp/phase-l'))
    p.add_argument('--baseline', type=Path, default=Path('tmp/phase-k'))
    p.add_argument('--revised', action='store_true')
    args = p.parse_args()
    build(args.root, args.baseline, args.revised)
