"""Replay both deployed recognition paths on the 190 Phase C paired line crops."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
from PIL import Image
from rapidfuzz.distance import Levenshtein

from dual_ocr import (RecognitionTaskModel, config, mx, net, german_print, eynollah,
                      tensorflow_predictor)
from mlx_eynollah import Eynollah
from ocr_review import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tensorflow', action='store_true')
    parser.add_argument('--batches', nargs='+', type=int, default=[16, 32, 64])
    parser.add_argument('--runs', type=int, default=3)
    args = parser.parse_args()
    out = Path('tmp/port')
    out.mkdir(exist_ok=True, parents=True)
    with open('tmp/phaseC/lines.tsv') as f:
        refs = list(csv.DictReader(f, delimiter='\t'))
    manifest = json.loads(Path('tmp/expC/manifest.json').read_text())[:190]
    assert [r['id'] for r in refs] == [r['id'] for r in manifest]
    lines = []
    for row in manifest:
        enhanced = Image.open(row['path']).convert('L')
        raw = cv2.imread(f"tmp/binphase/raw/{row['id']}.png", 0)
        assert raw.shape == enhanced.size[::-1]
        lines.append((0, (0, 0, *enhanced.size), enhanced, raw))
    truth = [normalize(r['text']) for r in refs]
    gp = [normalize(r['German Print MLX']) for r in refs]

    def measure(name, run, column='Nearest'):
        run(lines[:8])
        times = []
        previous = None
        for _ in range(args.runs):
            start = perf_counter()
            texts = run(lines)
            times.append(perf_counter() - start)
            assert previous is None or texts == previous
            previous = texts
        changes = [r['id'] for r, t in zip(refs, texts, strict=True) if t != r[column]]
        normalized = list(map(normalize, texts))
        edits = sum(Levenshtein.distance(a, b) for a, b in zip(truth, normalized, strict=True))
        conflicts = sum(a != b for a, b in zip(gp, normalized, strict=True))
        result = dict(name=name, seconds=times, median=median(times), edits=edits,
                      conflicts=conflicts, changes=changes, characters=sum(map(len, truth)))
        print(name, times, edits, 'edits,', len(changes), 'changes,', conflicts, 'conflicts', flush=True)
        (out/f'{name}.json').write_text(json.dumps(dict(**result, texts=texts), ensure_ascii=False, indent=2))

    mx.enable_compile()
    net._step = mx.compile(net._step)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    cfg = config(model, 'cpu', 96)
    engine = net.GermanPrint.load('models/german_print_fp16.safetensors')
    measure('german_print', lambda rows: list(german_print(rows, model, cfg, engine)), 'German Print MLX')
    for dtype, label in [(mx.float32, 'fp32'), (mx.float16, 'fp16')]:
        backend = Eynollah(dtype)
        for batch in args.batches:
            measure(f'{label}-{batch}', lambda rows: list(eynollah(rows, lambda tiles: backend.predict(tiles, batch))))
    if args.tensorflow:
        predict = tensorflow_predictor()
        measure('tensorflow', lambda rows: list(eynollah(rows, predict)))


if __name__ == '__main__':
    main()
