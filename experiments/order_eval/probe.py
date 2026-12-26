"""Frozen scan points -> fixed L3 rows; generate simplified pair scores."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import numpy as np

OUT = Path('tmp/order_eval')
GOLD = Path(__file__).with_name('gold.json')
assert sha256(GOLD.read_bytes()).hexdigest() == 'abc1000e4e71bfae5cecac84871a1af576ebdabd674e503f0a18eb7874e8f535'


def pages():
    for n, spec in json.loads(GOLD.read_text()).items():
        root = Path('tmp/phase-m/page'+n)
        assert sha256((root/'scan.jpg').read_bytes()).hexdigest() == spec['sha']
        page = json.loads((root/'reading.json').read_text())
        rows = {int(i): r for i, r in page['rows'].items()}
        pts = {}
        for kind in ('articles', 'distractors'):
            for name, points in spec[kind].items():
                for k, (x, y) in enumerate(points):
                    hits = []
                    for i, r in rows.items():
                        l, t, u, b = np.array(r['box']) * 850/page['width']
                        if l <= x <= u and t <= y <= b:
                            hits.append((abs((t+b)/2-y), i))
                    pts[f'{name}:{k}'] = min(hits)[1] if hits else None
        counts = Counter(pts.values())
        match = {p:i for p,i in pts.items() if i is not None and counts[i] == 1}
        yield n, page, rows, pts, match


def main():
    import onnxruntime as ort
    OUT.mkdir(exist_ok=True, parents=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession('tmp/flow/order.onnx', opts, providers=['CPUExecutionProvider'])
    inp, = net.get_inputs()
    _, h, w, _ = inp.shape
    for n, page, rows, pts, match in pages():
        units = sorted(set(rows[i]['unit'] for i in match.values()))
        print(n, len(match), '/', len(pts), len(units), {k:v for k,v in pts.items() if k not in match}, flush=True)
        masks = defaultdict(lambda:np.zeros((h,w), np.uint8))
        for r in rows.values():
            l,t,u,b = np.array(r['box'])*([w/page['width'],h/page['height']]*2)
            masks[r['unit']][int(t):int(np.ceil(b)),int(l):int(np.ceil(u))] = 1
        sample = np.empty((1,h,w,3), np.float32)
        sample[0,:,:,1] = np.maximum.reduce(list(masks.values()))/5
        scores = {u:{} for u in units}
        for a,b in permutations(units, 2):
            sample[0,:,:,0] = masks[a]/3
            sample[0,:,:,2] = masks[b]/3
            scores[a][b] = float(net.run(None,{inp.name:sample})[0][0,0])
        (OUT/f'{n}.json').write_text(json.dumps(scores,indent=1))


if __name__ == '__main__':
    main()
