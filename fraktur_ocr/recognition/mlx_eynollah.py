"""Eynollah general 20250930: one grayscale pass and a native width-10 CTC beam."""
from functools import cache
import importlib.util
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@mx.compile
def step(gates, h, c, recurrent):
    i, f, g, o = mx.split(mx.addmm(gates, h, recurrent), 4, axis=-1)
    c = mx.sigmoid(f) * c + mx.sigmoid(i) * mx.tanh(g)
    return mx.sigmoid(o) * mx.tanh(c), c


def pool(x, height=1):
    b, h, w, channels = x.shape
    return x.reshape(b, h//height, height, w//2, 2, channels).max(axis=(2, 4))


@cache
def rust_module():
    path = Path('tmp/port/eynollah_ctc.so').resolve()
    if not path.is_file():
        raise RuntimeError('Build the Rust decoder: (source kraken-env.sh && bash scripts/build_ctc.sh)')
    spec = importlib.util.spec_from_file_location('eynollah_ctc', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_decoder(chars, threads=8):
    return rust_module().Decoder(chars, threads).decode


class Eynollah:
    def __init__(self, dtype=mx.float16, *, threads=8):
        weights, meta = mx.load('models/eynollah-general.safetensors', return_metadata=True)
        self.w = {k: v.astype(dtype) for k, v in weights.items()}
        mx.eval(self.w)
        self.chars = json.loads(meta['chars'])
        self.dtype = dtype
        self.decoder = make_decoder(self.chars, threads)

    def bilstm(self, x, index):
        results = []
        for direction in ('forward', 'backward'):
            key = f'lstm{index}.{direction}'
            gates = mx.addmm(self.w[key+'.b'], x, self.w[key+'.w'])
            h = c = mx.zeros((x.shape[0], 512), dtype=self.dtype)
            states = []
            steps = range(x.shape[1])
            backward = direction == 'backward'
            for t in reversed(steps) if backward else steps:
                h, c = step(gates[:, t], h, c, self.w[key+'.r'])
                states.append(h)
            results.append(mx.stack(states[::-1] if backward else states, axis=1))
        return mx.concatenate(results, axis=-1)

    def forward(self, rgb):
        w = self.w
        x = mx.array(rgb).astype(self.dtype)
        for i in range(8):
            x = nn.relu(mx.conv2d(x, w[f'conv{i}.w'], padding=int(i != 7)) + w[f'conv{i}.b'])
            if i in (1, 3, 5):
                x = pool(x, 2 if i == 5 else 1)
        half = pool(x)
        quarter = pool(half)
        merged = (self.bilstm(x[:, 0], 0) + mx.repeat(self.bilstm(half[:, 0], 1), 2, axis=1)
                  + mx.repeat(self.bilstm(quarter[:, 0], 2), 4, axis=1))
        features = self.bilstm(merged, 3)
        # Conv1D mixes the 64 sequence positions into 280 CTC steps, not channels.
        x = w['time.w'] @ features + w['time.b'][None, :, None]
        x = nn.relu(x * w['scale'] + w['shift'])
        logits = mx.addmm(w['dense.b'], x, w['dense.w'])
        return mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)

    def decode(self, probs):
        return self.decoder(np.ascontiguousarray(probs))

    def predict(self, tiles, batch=64):
        for start in range(0, len(tiles), batch):
            probs = self.forward(np.stack(tiles[start:start+batch]))
            yield from self.decode(probs)
