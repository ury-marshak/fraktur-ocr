"""Compare exported readers with the Kraken CPU networks on frozen mixed widths."""
from argparse import ArgumentParser
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
import torch

from fraktur_ocr.bonn import SOURCES, levels, paths, sha256
from fraktur_ocr.recognition.bonn import Bonn, gp, load
from fraktur_ocr.review import normalize


class Compare:
    def __init__(self, native, port):
        self.native = native
        self.port = port
        self.error = 0

    def forward_mlx(self, inputs, lengths):
        native, sizes = self.native.nn(inputs, lengths)
        expected = native.squeeze(2).transpose(1, 2).contiguous().numpy()
        logits, actual = self.port.forward_mlx(inputs, lengths)
        np.testing.assert_array_equal(actual.numpy(), sizes.numpy())
        for a, b, n in zip(np.asarray(logits), expected, sizes.tolist(), strict=True):
            delta = float(np.abs(a[:n]-b[:n]).max())
            if not delta < 0.001:
                raise AssertionError(f'valid logit max abs error {delta}')
            self.error = max(self.error, delta)
        return mx.array(expected), sizes


def run(source, folder, limit):
    torch.set_num_threads(2)
    mx.set_cache_limit(256 * 1024**2)
    gp.load(threads=2)  # Enable the same compiled recurrent step as Engine.
    readers = load(folder, 2)
    for date, path in paths(folder).items():
        checkpoint = source / date / 'ocr.mlmodel'
        assert sha256(checkpoint) == SOURCES[date]
        model = gp.RecognitionTaskModel.load_model(str(checkpoint)).eval()
        cfg = model.resolve_config(gp.RecognitionInferenceConfig(
            num_line_workers=0, accelerator='cpu', device=1, num_threads=2, batch_size=4))
        vocab = sorted(model.net.codec.c2l, key=model.net.codec.c2l.get) + ['']
        cpu = Compare(model.net, Bonn.load(path, date))
        rows = json.loads((source / date / 'scores.json').read_text())
        selected = [r for r in rows if r['gp'] != r['ey']][:limit]
        crops = [levels(np.asarray(Image.open(Path('tmp/binphase/raw') / (r['id']+'.png')).convert('L')))
                 for r in selected]
        assert crops
        expected = gp.recognize(crops, cfg, cpu, gp.rust_module().Decoder(vocab, 2))
        actual = readers[date][1](crops)
        for row, (a, _), (b, _) in zip(selected, expected, actual, strict=True):
            assert a == b and normalize(b) == row['levels'], (date, row['id'], a, b, row['levels'])
        print(date, len(actual), 'exact raw readings; max valid logit abs error', cpu.error)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('tmp/flow/cg'))
    parser.add_argument('--models', type=Path, default=Path('tmp/bonn/models'))
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    run(args.source, args.models, args.limit)
