"""MLX inference for the two Eynollah B3 segmentation networks. Inputs/outputs are NHWC."""
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class LayoutNetwork:
    # Optional replacement for the pinned graph after the bottleneck projection.
    decode_features = None

    def __init__(self, kind, dtype=mx.float32):
        if kind not in ('main', 'textline'):
            raise ValueError(kind)
        weights, meta = mx.load(f'models/eynollah-{kind}.safetensors', return_metadata=True)
        self.size = tuple(json.loads(meta['size']))
        self.ops = json.loads(meta['ops'])
        self.dtype = dtype
        self.w = {k: v.astype(dtype) for k, v in weights.items()}
        mx.eval(self.w)
        self.pool = nn.MaxPool2d(3, stride=2)
        self.upsample = nn.Upsample(scale_factor=2, mode='linear', align_corners=False)

    def transformer(self, x):
        batch, h, w, channels = x.shape
        weights = self.w

        def dense(y, k):
            return mx.addmm(weights[k+'.b'], y, weights[k+'.w'])

        def norm(y, k):
            return mx.fast.layer_norm(y, weights[k+'.w'], weights[k+'.b'], 1e-6)

        x = dense(x.reshape(batch, h*w, channels), 'project') + weights['positions']
        for i in range(6):
            y = norm(x, f'{i}.norm0')
            q, k, v = [dense(y, f'{i}.{part}').reshape(batch, h*w, 6, 64).transpose(0, 2, 1, 3)
                       for part in ('query', 'key', 'value')]
            attention = mx.fast.scaled_dot_product_attention(q, k, v, scale=.125)
            x = x + dense(attention.transpose(0, 2, 1, 3).reshape(batch, h*w, 384), f'{i}.attention_output')
            y = norm(x, f'{i}.norm1')
            y = nn.gelu(dense(y, f'{i}.dense0'))
            x = x + nn.gelu(dense(y, f'{i}.dense1'))
        return x.reshape(batch, h, w, 64)

    def forward(self, rgb, mark=None):
        if rgb.shape[1:] != (*self.size, 3):
            raise ValueError(f'Expected RGB tiles of size {self.size}')
        states = {0: mx.array(rgb).astype(self.dtype)}
        for i, op, inputs, args in self.ops:
            if i == 1158:
                if mark:
                    mark('encoder', states[181], *(states[k] for k in (159, 116, 87, 61, 0)))
                states[1157] = self.transformer(states[181])
                if mark:
                    mark('transformer', states[1157])
            x = states[inputs[0]]
            if op == 'Conv':
                y = mx.conv2d(x, self.w[f'{i}.w'], **args) + self.w[f'{i}.b']
            elif op == 'BatchNormalization':
                y = x * self.w[f'{i}.w'] + self.w[f'{i}.b']
            elif op == 'Relu':
                y = nn.relu(x)
            elif op == 'Add':
                y = x + states[inputs[1]]
            elif op == 'MaxPool':
                y = self.pool(x)
            elif op == 'Pad':
                y = mx.pad(x, [(0, 0), (1, 0), (1, 0), (0, 0)])
            elif op == 'Resize':
                y = self.upsample(x)
            elif op == 'Concat':
                y = mx.concatenate([x, states[inputs[1]]], axis=-1)
            elif op == 'Softmax':
                y = mx.softmax(x.astype(mx.float32), axis=-1)
            else:
                raise ValueError(op)
            states[i] = y
            if i == 1159 and self.decode_features is not None:
                return self.decode_features(y, [states[k] for k in (159, 116, 87, 61, 0)])
            if mark and i in (1159, 1163, 1167, 1171, 1175, 1181):
                mark(f'decoder_{i}', y)
        return states[1181]

    def batch(self, tiles):
        return np.asarray(self.forward(tiles))

    def __call__(self, tile):
        return self.batch(tile[None])[0]
