"""Paired H region-replacement experiment on the 12 checked Wäsche development pages.

From the project root: source kraken-env.sh && PYTHONPATH=. python3 experiments/segmentation/h_ocr.py
Use --layout-only to avoid MLX, or --years 1897 1898 for a pilot. Rerun as H windows arrive.
"""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

from archive.experiments.heldout_regions import boxes, out as HELDOUT
from experiments.segmentation.h0 import CORPUS, ROOT as PILOT, sha
from fraktur_ocr.layout.crops import components, crop
from fraktur_ocr.review import normalize

ROOT = Path('tmp/H')
OUT = ROOT / 'ocr'
B = Path('tmp/expB')
REF = Path('archive/references/heldout-reference.tsv')
MODELS = ('ds', 'dl', 'v8', 'heron')
BASE = ('eynollah', 'B3')
KINDS = ('body', 'cap')
COUNTS = ('expected', 'detected', 'intact', 'missing', 'partial', 'fragmented', 'merged', 'extra', 'chars')


def page_inputs(year, dev, plan):
    # The year alone is ambiguous (e.g. two 1910 issues). Match the actual B scan.
    source, = HELDOUT.glob(f'{year}-*-levels.png')
    page = source.name.removesuffix('-levels.png')
    row, info = dev[page], plan[page]
    if (row['split'] != 'development' or row['publication'] != 'Illustrirte Wäsche-Zeitung'
            or info['file'] != row['file'] or row['file'] != f'development/{page}.jpg'
            or info['sha256'] != row['sha256'] or sha(CORPUS / row['file']) != row['sha256']):
        raise ValueError('development source mismatch')
    w, h = info['size']
    gray = cv2.imread(str(PILOT / source.name), 0)
    if gray is None or gray.shape != (h, w) or not np.array_equal(gray, cv2.imread(str(source), 0)):
        raise ValueError('B and H enhanced pixels differ')
    mask = cv2.imread(str(B / str(year) / 'lines.png'), 0)
    labels = cv2.imread(str(B / 'B3' / f'{year}.png'), -1)
    if (mask is None or labels is None or mask.shape != (round(h * 2000 / w), 2000)
            or labels.shape != mask.shape or not mask.any() or not labels.any()):
        raise ValueError('missing or incompatible B masks')
    return page, info, gray, mask, labels


def region_map(windows, size, shape):
    """B4-style hard ownership. h0.window already offset boxes into page coordinates."""
    w, h = size
    mh, mw = shape
    labels = np.zeros(shape, np.uint16)
    text = []
    for key, window in windows.items():
        x, y, r, b = window['rect']
        if key != '-'.join(map(str, window['rect'])) or not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError(f'invalid window {key}')
        for d in window['detections']:
            if d['kind'] != 'text':
                continue
            l, t, u, v = d['box']
            if not (x <= l < u <= r and y <= t < v <= b and 0 <= d['score'] <= 1):
                raise ValueError(f'invalid text detection in {key}')
            text.append(d)
    # Project half-open intervals as in nearest-neighbor resize of a page label map.
    for rid, d in enumerate(sorted(text, key=lambda d: d['score']), 1):
        l, t, r, b = d['box']
        x1, x2 = (l * mw + w - 1) // w, (r * mw + w - 1) // w
        y1, y2 = (t * mh + h - 1) // h, (b * mh + h - 1) // h
        labels[y1:y2, x1:x2] = rid
    return labels


def reconstruct(gray, mask, labels, crops):
    # With a fixed mask and OpenCV thread count the connected component IDs are
    # identical across arms. Only region ownership and resulting joins can change.
    cc, stats, groups = components(mask, labels)
    lines = []
    for _, group in groups:
        if group not in crops:
            crops[group] = crop(gray, cc, stats, group)
        if crops[group] is not None:
            lines.append((group, crops[group][0]))
    return lines


def select(lines, rect):
    """Experiment B's post-detection sample test. Never clip crossing lines."""
    l, t, r, b = rect
    selected = [(g, (x, y, u, v)) for g, (x, y, u, v) in lines
                if t <= (y+v)/2 < b and min(r, u)-max(l, x) >= .5*min(r-l, u-x)]
    # Region IDs encode confidence, not reading order. Use the same spatial
    # order for all arms, including B3; read co-linear fragments left to right.
    selected.sort(key=lambda line: sum(line[1][1::2]))
    rows = []
    for item in selected:
        _, y, _, v = item[1]
        if rows:
            _, top, _, bottom = rows[-1][0][1]
            if min(v, bottom)-max(y, top) >= .6*max(v-y, bottom-top):
                rows[-1].append(item)
                continue
        rows.append([item])
    return [item for row in rows for item in sorted(row, key=lambda line: line[1][0])]


def reference_blocks(year, gray, baseline, refs, skipped):
    # The manual annotations are blocks, not precise line boxes. Require a
    # one-for-one replay of the frozen B3 sample before using its component IDs.
    h, w = gray.shape
    frozen = B / str(year) / 'B3.json'
    if not frozen.is_file():
        skipped.append(f'{year}: missing frozen B3 geometry')
        return {}
    old = [(None, row['box']) for row in json.loads(frozen.read_text())]
    blocks = {}
    for kind, box in zip(KINDS, boxes[year], strict=True):
        rect = [p*w/700 for p in box]
        l, t, r, b = rect
        sample = select(baseline, rect)
        expected = refs[year, kind]
        if (not (0 <= l < r <= w and 0 <= t < b <= h) or len(sample) != len(expected)
                or [bounds for _, bounds in sample] != [bounds for _, bounds in select(old, rect)]):
            skipped.append(f'{year} {kind}: invalid rectangle, count or frozen B3 geometry')
            continue
        blocks[kind] = rect, [g for g, _ in sample], normalize(' '.join(expected))
    return blocks


def layout(reference, predicted):
    """Counts of affected reference lines; a split and a merge can co-occur."""
    counts = dict.fromkeys(('intact', 'missing', 'partial', 'fragmented', 'merged'), 0)
    for group in reference:
        ids = set(group)
        hits = [g for g in predicted if ids.intersection(g)]
        counts['intact'] += group in hits
        counts['missing'] += not hits
        counts['partial'] += bool(hits and ids.difference(*hits))
        counts['fragmented'] += len(hits) > 1
        counts['merged'] += any(not ids.issuperset(g) for g in hits)
    checked = set().union(*reference)
    counts['extra'] = sum(checked.isdisjoint(g) for g in predicted)
    return counts


def evaluate_page(year, inputs, refs, images, rows, coverage, skipped):
    page, info, gray, mask, labels = inputs
    crops = {}
    baseline = reconstruct(gray, mask, labels, crops)
    blocks = reference_blocks(year, gray, baseline, refs, skipped)

    def record(model, arm, lines):
        for kind, (rect, reference, text) in blocks.items():
            selected = select(lines, rect)
            groups = [g for g, _ in selected]
            keys = [(page, g) for g in groups]
            for key in keys:
                images[key] = crops[key[1]][1]
            rows.append(dict(model=model, arm=arm, page=page, kind=kind,
                             expected=len(reference), detected=len(groups), **layout(reference, groups),
                             chars=len(text), reference=text, keys=keys,
                             groups=json.dumps(groups), boxes=json.dumps([box for _, box in selected])))

    record(*BASE, baseline)
    for model in MODELS:
        path = ROOT / model / f'{page}.json'
        # h_run writes .part then renames. Take one snapshot for all arms.
        data = json.loads(path.read_text()) if path.exists() else {}
        for arm, ids in info['arms'].items():
            if not arm.startswith(('H1', 'H2')):
                continue
            missing = [k for k in ids if k not in data]
            coverage.append(dict(model=model, arm=arm, page=page, required=len(ids),
                                 missing=len(missing), missing_ids=' '.join(missing), valid_blocks=len(blocks)))
            if missing or not blocks:
                continue
            labels = region_map({k: data[k] for k in ids}, info['size'], mask.shape)
            record(model, arm, reconstruct(gray, mask, labels, crops))


def score(rows, images, layout_only):
    texts = {}
    if not layout_only and images:
        from fraktur_ocr.recognition import german_print as gp
        engine = gp.load(threads=2)
        keys = sorted(images, key=lambda k: images[k].width / images[k].height)
        for i in range(0, len(keys), 48):
            batch = keys[i:i+48]
            results = gp.recognize([images[k] for k in batch], *engine)
            texts.update((k, text) for k, (text, _) in zip(batch, results, strict=True))
    baseline = {}
    for row in rows:
        keys = row.pop('keys')
        pair = row['page'], row['kind']
        if layout_only:
            row.update(text='', edits='', b3_edits='', delta_edits='')
            continue
        text = normalize(' '.join(texts[k] for k in keys))
        edits = Levenshtein.distance(row['reference'], text)
        if (row['model'], row['arm']) == BASE:
            baseline[pair] = edits
        row.update(text=text, edits=edits, b3_edits=baseline[pair], delta_edits=edits-baseline[pair])


def summarize(model, arm, rows, layout_only):
    paired = [r for r in rows if (r['model'], r['arm']) == (model, arm)]
    counts = {k: sum(r[k] for r in paired) for k in COUNTS}
    status = 'complete' if counts['expected'] == 98 else 'partial' if paired else 'pending'
    result = dict(model=model, arm=arm, status=status, pages=len({r['page'] for r in paired}),
                  blocks=len(paired), **counts)
    for kind in KINDS:
        subset = [r for r in paired if r['kind'] == kind]
        result[f'{kind}_lines'] = sum(r['expected'] for r in subset)
        result[f'{kind}_delta_edits'] = (sum(r['delta_edits'] for r in subset)
                                         if subset and not layout_only else '')
    if not paired or layout_only:
        return dict(result, edits='', b3_edits='', delta_edits='', cer='', b3_cer='', delta_pp='', better='', worse='')
    edits = sum(r['edits'] for r in paired)
    base = sum(r['b3_edits'] for r in paired)
    chars = counts['chars']
    return dict(result, edits=edits, b3_edits=base, delta_edits=edits-base, cer=round(edits/chars, 7),
                b3_cer=round(base/chars, 7), delta_pp=round(100*(edits-base)/chars, 5),
                better=sum(r['delta_edits'] < 0 for r in paired), worse=sum(r['delta_edits'] > 0 for r in paired))


def table(name, records):
    with (OUT / name).open('w', newline='') as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), delimiter='\t')
            writer.writeheader()
            writer.writerows(records)


def report(metrics, skipped, unique, layout_only, elapsed):
    base = metrics[0]
    method = 'Layout only (no OCR)' if layout_only else 'German Print MLX FP16, Rust CTC, no corrections'
    totals = {s: sum(r['status'] == s for r in metrics[1:]) for s in ('complete', 'partial', 'pending')}
    notes = [f'# H sampled region replacement — {method}', '',
             f"B3: {base['expected']}/98 checked lines, {base['blocks']}/24 blocks on {base['pages']}/12 development pages. "
             f'{unique} distinct sampled crops across all arms. Elapsed: {elapsed:.1f} s.', '',
             f"Of {len(metrics)-1} model/arm pairs: {totals['complete']} cover all 98 lines, "
             f"{totals['partial']} have partial coverage, {totals['pending']} have no usable pairs yet.", '',
             'Each row compares with B3 **only on its own paired blocks**. Do not rank unequal subsets. '
             'Unavailable windows are skipped, not misses. A complete arm with no text is scored as empty. '
             'See coverage.tsv for missing windows, blocks.tsv for paired evidence and metrics.tsv for totals.', '',
             '| Model | Arm | Pages | Lines | Intact | Missing | Split | Merged | CER | Paired B3 | Δ edits |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if not r['blocks']:
            continue
        ocr = '— | — | —' if layout_only else f"{r['cer']:.3%} | {r['b3_cer']:.3%} | {r['delta_edits']:+d}"
        notes.append(f"| {r['model']} | {r['arm']} | {r['pages']} | {r['expected']} | {r['intact']} | "
                     f"{r['missing']} | {r['fragmented']} | {r['merged']} | {ocr} |")
    if not layout_only:
        notes += ['', '## Full-page replacement (H1a)', '']
        for r in metrics:
            if r['arm'] == 'H1a' and r['blocks']:
                shifts = ', '.join(f"{k} {r[k + '_delta_edits']:+d}" for k in KINDS if r[k + '_lines'])
                notes.append(f"- {r['model']}: {r['better']} better and {r['worse']} worse of {r['blocks']} "
                             f"paired blocks; change in edits: {shifts}.")
        if not any(r['arm'] == 'H1a' and r['blocks'] for r in metrics):
            notes.append('No H1a pairs available yet.')
    notes += ['', '## Protocol and limits', '',
              '- Only archive/references/heldout-reference.tsv and the original 700px preview body/caption rectangles. '
              'Check development identity, equal enhanced pixels, mask geometry, sample count and replayed B3 boxes. '
              'No ground truth outside these blocks; not a page recall or reading-order test.',
              '- Fixed full-page `tmp/expB/<year>/lines.png` and B3 region PNG baseline. Alternatives use only H kind=text '
              'at saved thresholds. Each box is its own region; highest score owns overlaps (last on ties). No stitching. '
              'Production component voting, within-region joining and masked deskewed crops are unchanged.',
              '- As in B, keep whole lines with center y in the block and horizontal overlap ≥50% of the smaller width. '
              'Sort spatially, left to right for ≥60% vertical overlap of the taller line. No OCR-based alignment. '
              'CER = summed normalized block edit distance / summed reference characters including inter-line spaces '
              '(fraktur_ocr.review.normalize). Missing, extra and crossing text count. Δ = arm minus paired B3; '
              'delta_pp is percentage points, better/worse count blocks.',
              '- Intact means identical B3 component group, not independently annotated line accuracy. Missing = no shared '
              'component; partial = some but not all; fragmented = multiple hits; merged = hit includes foreign components. '
              'These flags may overlap. Extra counts predictions sharing no sampled component. Group IDs are page-local. '
              'B3 is intact by construction; only CER uses the checked text.', '',
              '## Exclusions', '', *[f'- {s}' for s in skipped or ['None beyond missing windows or a requested subset.']]]
    (OUT / 'analysis.md').write_text('\n'.join(notes) + '\n')
    print(notes[2], f"{sum(bool(r['blocks']) for r in metrics[1:])}/{len(metrics)-1} alternatives scored. See {OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', nargs='+', type=int, choices=sorted(boxes), default=sorted(boxes))
    parser.add_argument('--layout-only', action='store_true')
    args = parser.parse_args()
    start = monotonic()
    cv2.setNumThreads(1)
    with REF.open() as f:
        refs = {(int(y), k): text.split('|') for y, k, text in csv.reader(f, delimiter='\t')}
    if set(refs) != {(y, k) for y in boxes for k in KINDS} or sum(map(len, refs.values())) != 98:
        raise ValueError('expected 98 checked lines in the 24 B samples')
    with (CORPUS / 'development.tsv').open() as f:
        dev = {Path(r['file']).stem: r for r in csv.DictReader(f, delimiter='\t')}
    plan = json.loads((ROOT / 'plan.json').read_text())
    arms = sorted({a for info in plan.values() for a in info['arms'] if a.startswith(('H1', 'H2'))})
    images, rows, coverage, skipped = {}, [], [], []
    for year in sorted(set(args.years)):
        try:
            inputs = page_inputs(year, dev, plan)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            skipped.append(f'{year}: {exc}')
            continue
        evaluate_page(year, inputs, refs, images, rows, coverage, skipped)
        print(year, len(rows), 'cumulative block results', flush=True)
    score(rows, images, args.layout_only)
    pairs = [BASE] + [(m, a) for m in MODELS for a in arms]
    metrics = [summarize(*pair, rows, args.layout_only) for pair in pairs]
    OUT.mkdir(exist_ok=True)
    table('metrics.tsv', metrics)
    table('blocks.tsv', rows)
    table('coverage.tsv', coverage)
    report(metrics, skipped, len(images), args.layout_only, monotonic()-start)


if __name__ == '__main__':
    main()
