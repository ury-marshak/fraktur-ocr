"""Synthetic Phase H regression checks. Run like h_metrics.py; no sweep required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h_metrics as metrics


def check():
    size = [10, 10]
    full, left, right = '0-0-10-10', '0-0-5-10', '5-0-10-10'
    first, second = '0-0-6-10', '4-0-10-10'
    split = 'bazar-1888-221'
    arms = {'H1a': [full], 'H2a2': [first, second], 'H3b': [left, right]}
    pages = {p: dict(size=size, arms=arms, category='blank' if p == 'blank' else 'prose')
             for p in (split, 'second', 'blank')}
    sources = {
        'h0_reference.json': {split: dict(size=size, text=[[0, 0, 5, 4], [5, 0, 10, 4], [2, 2, 8, 4]],
                                        picture=[[0, 4, 10, 6]], pattern=[[0, 6, 5, 10]])},
        'h_reference.json': {split: dict(size=[20, 20], text=[[0, 0, 10, 8]], paper=[[10, 12, 20, 20]]),
                             'second': dict(size=size, text=[[0, 0, 2, 5]])},
    }

    def win(key, *boxes):
        return dict(rect=list(map(int, key.split('-'))), seconds=1.25,
                    detections=[dict(kind='text', box=box) for box in boxes])

    def store(model, page, data):
        (root / model).mkdir(exist_ok=True)
        (root / model / f'{page}.json').write_text(json.dumps(data))

    with TemporaryDirectory() as tmp, patch.object(metrics, 'inputs', return_value=(pages, sources)):
        root = Path(tmp)
        store('eynollah', split, {full: win(full), left: win(left, [0, 0, 4, 4]), right: win(right)})
        store('ds', split, {full: win(full, [2, 0, 10, 10]), first: win(first, [2, 0, 6, 10]),
                            second: win(second, [4, 0, 10, 10])})
        store('v8', split, {full: win(full, [0, 0, 3, 4]), first: win(first)})
        store('ds', 'second', {full: win(full)})
        store('v8', 'blank', {full: win(full, [0, 0, 2, 10])})
        data = metrics.generate(root, None, 10)
        rows = {(r['page'], r['model'], r['arm']): r for r in data['pages'] if r['layer'] == 'text'}
        r = rows[split, 'ds', 'H2a2']
        assert (r['text_covered'], r['text_px'], r['hits'], r['patches']) == (32, 40, 2, 3)
        assert (r['picture_rate'], r['pattern_rate'], r['paper_rate'], r['seconds']) == (.8, .6, 1, 2.5)
        assert (r['default_covered'], r['recovered_px'], r['lost_px']) == (16, 24, 8)
        assert (r['default_hits'], r['recovered_hits'], r['lost_hits']) == (1, 2, 1)
        assert rows[split, 'v8', 'H2a2']['status'] == 'partial'
        assert rows[split, 'v8', 'H2a2']['text_rate'] is None
        summary = {r['model']: r for r in data['metrics'] if r['layer'] == 'text' and r['arm'] == 'H1a'}
        assert summary['v8']['blank_macro'] == .2 and summary['v8']['blank_pages'] == 1
        assert (summary['ds']['text_macro'], summary['ds']['text_pooled'], summary['ds']['paired_pages']) == (.4, .64, 1)
        # H2a2 has higher coverage but misses the second text page. Tied picture arms use plan order.
        assert data['best'] == {'text:ds': 'H1a', 'picture:ds': 'H1a', 'picture:v8': 'H1a'}
        pair = next(r for r in data['complement'] if r['layer'] == 'text' and r['model_a'] == 'v8'
                    and r['model_b'] == 'ds' and r['arm_a'] == r['arm_b'] == 'H1a')
        assert (pair['pages'], pair['text_macro'], pair['either_hits'], pair['union_hits']) == (1, 1, 2, 3)
        assert abs(pair['gain_macro'] - .2) < 1e-12
        assert 'Partial snapshot' in metrics.report(data)
        store('eynollah', split, {full: win(full), left: win(left)})
        rows, meta = metrics.score_page(root, split, pages[split], sources, 10, {})
        assert not meta['default_available'] and all(r['default_covered'] is None for r in rows)

    box = dict(kind='text', box=[0, 0, 10, 10], polygon=[[0, 0], [2, 0], [0, 2]])
    window = dict(rect=[0, 0, 10, 10], detections=[box, box])
    assert metrics.raster([window], 'text', size, size).sum() == 6
    box['polygon'].pop()
    assert metrics.raster([window], 'text', size, size).sum() == 100
    window['rect'] = [0, 0, 50, 50]
    box.update(box=window['rect'], polygon=[[0, 0], [49, 0], [49, 49], [0, 49]])
    assert metrics.raster([window], 'text', [100, 100], size).sum() == 25


if __name__ == '__main__':
    check()
    print('Phase H synthetic checks passed')
