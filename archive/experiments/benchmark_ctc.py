"""Compare native decoders on identical Eynollah tensors and time full recognition."""
import json
import resource
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from mlx_eynollah import Eynollah, make_decoder, mx

ROOT = Path('tmp/port')
ARMS = ['rust-line', 'rust-1', 'rust-2', 'rust-4', 'rust-8', 'rust-12']


def decoder(name, chars):
    if name == 'rust-line':
        single = make_decoder(chars, threads=1)
        return lambda batch: [single(batch[i:i+1])[0] for i in range(len(batch))]
    return make_decoder(chars, threads=int(name.split('-')[1]))


def worker(folder, name):
    # Fresh process per arm so peak RSS isn't inherited from earlier GPU passes.
    chars = json.loads((folder/'chars.json').read_text())
    probs = np.load(folder/'probs.npy')
    decode = decoder(name, chars)

    def run():
        return [s for i in range(0, len(probs), 64) for s in decode(probs[i:i+64])]

    expected = run()
    times = []
    for _ in range(7):
        start = perf_counter()
        result = run()
        times.append(perf_counter() - start)
        assert result == expected
    print(json.dumps(dict(texts=result, seconds=times, median=median(times),
                          peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def main():
    import cv2
    from PIL import Image
    from dual_ocr import eynollah

    manifest = json.loads(Path('tmp/expC/manifest.json').read_text())[:190]
    lines = [(0, None, Image.open(r['path']).convert('L'),
              cv2.imread(f"tmp/binphase/raw/{r['id']}.png", 0)) for r in manifest]
    assert len(lines) == 190
    results = {}
    for label, dtype in [('fp16', mx.float16), ('fp32', mx.float32)]:
        model = Eynollah(dtype)
        batches = []

        def capture(tiles):
            for i in range(0, len(tiles), 64):
                probs = np.ascontiguousarray(model.forward(np.stack(tiles[i:i+64])))
                batches.append(probs)
                yield from model.decode(probs)

        baseline = list(eynollah(lines, capture))
        assert baseline == json.loads((ROOT/f'{label}-64.json').read_text())['texts']
        with TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            (folder/'chars.json').write_text(json.dumps(model.chars))
            np.save(folder/'probs.npy', np.concatenate(batches))
            print(label, sum(map(len, batches)), 'pieces', flush=True)
            batches.clear()
            scores = results[label] = {}
            for name in ARMS:
                data = json.loads(subprocess.check_output([sys.executable, __file__, tmp, name]))
                texts = data.pop('texts')
                if name == 'rust-line':
                    expected = texts
                assert texts == expected, (name, 'CTC mismatch')
                scores[name] = data
                print(name, round(data['median'] * 1000, 2), 'ms,', round(data['peak_rss']/2**20, 1), 'MiB', flush=True)
        # Interleave complete warmed passes, including splitting, normalization and joining.
        arms = ['rust-line', 'rust-1', 'rust-8', 'rust-12']
        decoders = {name: decoder(name, model.chars) for name in arms}
        for i in range(5):
            for name in arms[i % len(arms):] + arms[:i % len(arms)]:
                model.decoder = decoders[name]
                start = perf_counter()
                output = list(eynollah(lines, model.predict))
                seconds = perf_counter() - start
                assert output == baseline
                scores[name].setdefault('recognition', []).append(seconds)
        for name in arms:
            print(label, name, 'full', median(scores[name]['recognition']), flush=True)
        (ROOT/'ctc-benchmark.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 3:
        worker(Path(sys.argv[1]), sys.argv[2])
    else:
        main()
