"""Pinned Bonn ports of the shared Kraken CNN/BiLSTM architecture."""
from functools import partial
import hashlib
import json

import mlx.core as mx
import numpy as np

from ..bonn import SOURCES, paths, sha256
from . import german_print as gp
from .mlx_german_print import GermanPrint, vocabulary


FINGERPRINTS = {
    '2024-09-24': 'b06d4a350df5f6a85e8a89a3466cb44386d8a372e5a64157f51ef96b24a3d6f1',
    '2025-05-14': '719377403d9ff6caeea30f97959c63d1c6fe047c1854d95cc261e0e3ab052670',
}


class Bonn(GermanPrint):
    format = 'bonn-mlx-fp32-v1'

    @staticmethod
    def _vocabulary(codec, classes):
        return vocabulary(codec, classes, allowed=(182, 186))

    @classmethod
    def load(cls, path, date):
        tensors, meta = mx.load(str(path), return_metadata=True)
        if meta.get('source_sha256') != SOURCES[date] or meta.get('padding') != '16':
            raise ValueError(f'Wrong Bonn checkpoint or padding: {path}')
        if any(t.dtype != mx.float32 for t in tensors.values()):
            raise ValueError(f'Expected FP32: {path}')
        model = cls._restore(path, tensors, meta)
        if model.fingerprint() != FINGERPRINTS[date]:
            raise ValueError(f'Unexpected Bonn codec or tensors: {path}')
        return model

    def fingerprint(self):
        # Safetensors header ordering may vary; pin the actual codec and tensors.
        h = hashlib.sha256(json.dumps(self.chars, sort_keys=True).encode())
        for name, tensor in sorted(self.tensors().items()):
            h.update(f'{name}:{tensor.shape}'.encode())
            h.update(np.asarray(tensor).tobytes())
        return h.hexdigest()


def load(folder, threads):
    readers = {}
    for date, path in paths(folder).items():
        model = Bonn.load(path, date)
        vocab = [model.chars[i] for i in range(1, len(model.chars)+1)] + ['']
        decoder = gp.rust_module().Decoder(vocab, threads)
        cfg = gp.RecognitionInferenceConfig(padding=16, batch_size=4)
        info = dict(source_sha256=SOURCES[date], weights_sha256=sha256(path))
        readers[date] = info, partial(gp.recognize, cfg=cfg, engine=model, decoder=decoder)
    return readers
