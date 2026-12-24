"""Development-only Eynollah line geometry comparison from cached Phase H windows."""
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from h0 import CORPUS
from h_metrics import ROOT, SPLIT, WINDOWS, predictions
from h_metrics_report import STYLE


def area(boxes):
    return np.maximum(0, boxes[..., 2:] - boxes[..., :2]).prod(axis=-1)


def compare(refs, windows):
    # Keep raw support from overlapping windows; boxes are already page-relative.
    rects = np.array([w['rect'] for w in windows])
    lines = [(i, d['box']) for i, w in enumerate(windows)
             for d in w['detections'] if d['kind'] == 'line']
    source = np.array([i for i, _ in lines], dtype=int)
    boxes = np.array([box for _, box in lines]).reshape(-1, 4)
    sizes = area(boxes)
    retained = duplicates = fragments = 0
    for ref in np.asarray(refs):
        size = area(ref)
        left = np.maximum(ref[:2], boxes[:, :2])
        right = np.minimum(ref[2:], boxes[:, 2:])
        overlap = np.maximum(0, right - left).prod(axis=1)
        hits = overlap / (size + sizes - overlap) >= .5
        if hits.any():
            retained += 1
            duplicates += int(hits.sum() >= 2)
            continue

        # A missed line may survive as separate pieces on either side of a crop.
        pieces = np.flatnonzero((overlap >= .15 * size) & (overlap >= .7 * sizes))
        for i, j in combinations(pieces, 2):
            if source[i] == source[j] or overlap[i] + overlap[j] < .6 * size:
                continue
            a, b = rects[source[i]], rects[source[j]]
            # An actual window edge must separate the two clipped intersections.
            if (np.any((right[i] <= a[2:]) & (a[2:] <= left[j])) or
                    np.any((right[j] <= b[2:]) & (b[2:] <= left[i])) or
                    np.any((right[i] <= b[:2]) & (b[:2] <= left[j])) or
                    np.any((right[j] <= a[:2]) & (a[:2] <= left[i]))):
                fragments += 1
                break
    n = len(refs)
    return dict(baseline_lines=n, candidate_lines=len(lines), retained=retained,
                retention=retained / n if n else None, missed=n - retained,
                possible_fragments=fragments, duplicate_support=duplicates)


def page_rows(page, plan):
    baseline = 'H3b' if page in SPLIT else 'H1a'
    arms = plan.get('arms', {})
    wanted = {key for arm in (*WINDOWS, baseline) for key in arms.get(arm, [])}
    data, bad = predictions(ROOT / 'eynollah' / f'{page}.json', wanted, plan.get('size', (0, 0)))

    def load(arm):
        keys = arms.get(arm, [])
        if len(keys) != WINDOWS.get(arm, 2) or len(set(keys)) != len(keys):
            return 'incomplete plan', []
        if bad.intersection(keys):
            return 'invalid', []
        if not data.keys() >= set(keys):
            return 'partial' if data.keys() & set(keys) else 'missing', []
        return 'complete', [data[k] for k in keys]

    base_status, base = load(baseline)
    refs = [d['box'] for w in base for d in w['detections'] if d['kind'] == 'line']
    for arm in WINDOWS:
        status, windows = load(arm)
        row = dict(page=page, baseline=baseline, baseline_status=base_status, arm=arm, status=status)
        if base and windows:
            row.update(compare(refs, windows))
        yield row


def report(rows, total):
    complete = [r for r in rows if 'retained' in r]
    pages = {r['page'] for r in complete}
    table = []
    for arm in WINDOWS:
        group = [r for r in complete if r['arm'] == arm]
        n, kept, fragments, duplicates = (sum(r[k] for r in group) for k in
                                          ('baseline_lines', 'retained', 'possible_fragments', 'duplicate_support'))
        rate = f'{kept / n:.1%}' if n else '—'
        table.append(f'<tr><th>{arm}</th><td>{len(group)}</td><td>{n}</td><td>{kept}</td>'
                     f'<td>{rate}</td><td>{n-kept}</td><td>{fragments}</td><td>{duplicates}</td></tr>')
    return f'''<!doctype html><meta charset="utf-8"><title>Eynollah line retention</title>
<style>{STYLE}</style><main><h1>Eynollah line retention</h1>
<p class="note">Geometry consistency, not accuracy. The baseline is another prediction, not ground truth.</p>
<p>{len(pages)}/{total} development pages have at least one complete comparison. Only complete pairs count;
page sets can differ. <a href="retention.tsv">Page × arm TSV with cache status</a></p>
<p>Baseline: H3b on bazar-1888-066 and -221, H1a elsewhere (so H1a mostly compares to itself).
Each baseline line is retained if its best page-space line-box IoU is ≥ 0.5, without one-to-one assignment.
Rates pool lines; empty baselines add no weight. Duplicate support means ≥ 2 raw boxes meet the threshold,
including expected overlap between crops.</p>
<div class="scroll"><table><thead><tr><th>Arm</th><th>Pages</th><th>Baseline</th><th>Retained</th>
<th>Rate</th><th>Missed</th><th>Possible seam splits</th><th>Duplicate support</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<p>Possible seam splits are missed lines with two pieces from different windows separated by a crop edge
inside the baseline. Each piece overlaps the baseline by ≥ 70% of its own area and covers ≥ 15% of the
baseline; together they cover ≥ 60%. Both diagnostics count baseline lines once, not box pairs.</p></main>'''


def main():
    plan = json.loads((ROOT / 'plan.json').read_text())
    with (CORPUS / 'development.tsv').open() as f:
        pages = [Path(r['file']).stem for r in csv.DictReader(f, delimiter='\t') if r['split'] == 'development']
    rows = [row for page in pages for row in page_rows(page, plan.get(page, {}))]
    fields = ['page', 'baseline', 'baseline_status', 'arm', 'status', 'baseline_lines', 'candidate_lines',
              'retained', 'retention', 'missed', 'possible_fragments', 'duplicate_support']
    with (ROOT / 'retention.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    path = ROOT / 'retention.html'
    path.write_text(report(rows, len(pages)), encoding='utf-8')
    print(f"{path}: {sum('retained' in r for r in rows)}/{len(rows)} complete comparisons")


if __name__ == '__main__':
    main()
