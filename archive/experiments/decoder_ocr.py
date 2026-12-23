"""Replay only altered crop pairs from validate_decoder.py with both recognizers."""
import json

import cv2
from PIL import Image

from dual_ocr import RecognitionTaskModel, config, eynollah, german_print, mx, net
from mlx_eynollah import Eynollah
from ocr_review import compare
from validate_decoder import ROOT


def load(key):
    enhanced = Image.open(ROOT/f'{key}-enh.png').convert('L')
    raw = cv2.imread(str(ROOT/f'{key}-raw.png'), 0)
    assert raw.shape == enhanced.size[::-1]
    return 0, (0, 0, *enhanced.size), enhanced, raw


def main():
    rows = json.loads((ROOT/'pages.json').read_text())
    counts = {r['year']: r['lines'] for r in rows if r['arm'] == 'E0'}
    if any(counts[r['year']] != r['lines'] for r in rows):
        raise ValueError('Line counts changed: cannot match by index')
    mx.enable_compile()
    net._step = mx.compile(net._step)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    gp = model, config(model, 'cpu', 96), net.GermanPrint.load('models/german_print_fp16.safetensors')
    predict = Eynollah(mx.float32).predict

    def recognize(keys, arm):
        lines = [load(f'{arm}-{k}') for k in keys]
        return [compare(a, b) for a, b in zip(german_print(lines, *gp), eynollah(lines, predict), strict=True)]

    results = {}
    for arm in sorted(set(r['arm'] for r in rows) - {'E0'}):
        keys = [f"{r['year']}-{i}" for r in rows if r['arm'] == arm for i in r['changed']]
        pairs = []
        if keys:
            ref, test = recognize(keys, 'E0'), recognize(keys, arm)
            pairs = [dict(id=k, baseline=a, candidate=b)
                     for k, a, b in zip(keys, ref, test, strict=True) if a != b]
        results[arm] = dict(replayed=len(keys), differences=pairs)
        print(arm, len(keys), 'replayed,', len(pairs), 'changed readings')
    (ROOT/'ocr.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
