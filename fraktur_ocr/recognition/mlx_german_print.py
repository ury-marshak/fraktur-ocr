"""MLX forward pass for Mannheim German Print and Digitue Kraken checkpoints.

Kraken handles line extraction and geometry. Use decode() for MLX greedy CTC
or __call__() for full logits and the original PyTorch decoder.
"""
import json
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch


def _step(x, h, c, recurrent, valid):
    i, f, g, o = mx.split(mx.addmm(x, h, recurrent), 4, axis=-1)
    c = mx.sigmoid(f) * c + mx.sigmoid(i) * mx.tanh(g)
    h = mx.sigmoid(o) * mx.tanh(c)
    # PyTorch uses pack_padded_sequence. In particular, the backward
    # recurrence must start with zero state at each line's true right edge.
    return mx.where(valid, h, 0), mx.where(valid, c, 0)


def _direction(x, lengths, weights, backwards):
    wx, wh, bias = weights
    gates = mx.addmm(bias, x, wx)
    h = c = mx.zeros((x.shape[0], wh.shape[0]), dtype=x.dtype)
    states = []
    steps = range(x.shape[1])
    for t in reversed(steps) if backwards else steps:
        h, c = _step(gates[:, t], h, c, wh, lengths > t)
        states.append(h)
    if backwards:
        states.reverse()
    return mx.stack(states, axis=1)


def vocabulary(codec, classes, allowed=(250, 284)):
    if classes not in allowed or len(codec) != classes-1 or any(len(v) != 1 for v in codec.values()):
        raise ValueError('Expected one codec entry per nonblank output')
    chars = {v[0]: char for char, v in codec.items()}
    if set(chars) != set(range(1, classes)):
        raise ValueError('Expected contiguous labels with CTC blank 0')
    return chars


def greedy_ctc(logits, sizes, chars, mark=None):
    # Only materialize the winning label and probability for each timestep.
    probs = mx.softmax(logits, axis=-1)
    labels = mx.argmax(probs, axis=-1)
    confidence = mx.max(probs, axis=-1)
    mx.eval(labels, confidence)
    labels, confidence = np.asarray(labels), np.asarray(confidence)
    if mark:
        mark('MLX softmax + reductions')
    sequences = []
    for row, scores, size in zip(labels, confidence, sizes, strict=True):
        row = row[:size]
        if not len(row):
            sequences.append([])
            continue
        # Collapse runs before removing blanks. Kraken uses inclusive ends.
        starts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1]
        ends = np.r_[starts[1:], len(row)] - 1
        peaks = np.maximum.reduceat(scores[:size], starts)
        sequences.append([(char, start, end, peak)
                          for label, start, end, peak in zip(row[starts].tolist(), starts.tolist(),
                                                             ends.tolist(), peaks.tolist())
                          if label for char in chars[label]])
    if mark:
        mark('CTC runs + vocabulary')
    return sequences


class GermanPrint:
    format = 'german-print-mlx-v1'

    @staticmethod
    def _vocabulary(codec, classes):
        return vocabulary(codec, classes)

    def __init__(self, net, precision='float32'):
        if net.input != (1, 1, 120, 0):
            raise ValueError('Expected a 120-pixel grayscale input')
        self.dtype = {'float32': mx.float32, 'float16': mx.float16}[precision]
        self.chars = self._vocabulary(net.codec.c2l, net.nn.O_18.lin.out_features)
        params = net.nn.state_dict()

        def param(key):
            return mx.array(params[key].detach().cpu().numpy()).astype(self.dtype)

        self.convs = []
        for idx in (0, 3, 6, 9):
            prefix = f'C_{idx}.co.'
            kernel = param(prefix+'weight').transpose(0, 2, 3, 1)  # OIHW -> OHWI
            self.convs.append((kernel, param(prefix+'bias')))
        self.pool = nn.MaxPool2d(2, stride=2)
        self.lstms = []
        for idx in (12, 14, 16):
            pair = []
            for suffix in ('', '_reverse'):
                def gate(name):
                    return param(f'L_{idx}.layer.{name}_l0{suffix}')
                pair.append((gate('weight_ih').T, gate('weight_hh').T,
                             gate('bias_ih') + gate('bias_hh')))
            self.lstms.append(pair)
        self.output = param('O_18.lin.weight').T, param('O_18.lin.bias')
        mx.eval(self.convs, self.lstms, self.output)

    def tensors(self):
        from mlx.utils import tree_flatten
        return dict(tree_flatten(dict(convs=self.convs, lstms=self.lstms, output=self.output)))

    def save(self, path, metadata):
        mx.save_safetensors(str(path), self.tensors(),
                            metadata={**metadata, 'format': self.format})

    @classmethod
    def load(cls, path):
        tensors, metadata = mx.load(str(path), return_metadata=True)
        return cls._restore(path, tensors, metadata)

    @classmethod
    def _restore(cls, path, tensors, metadata):
        from mlx.utils import tree_unflatten
        if metadata.get('format') != cls.format:
            raise ValueError(f'Unexpected weight format in {path}')
        weights = tree_unflatten(list(tensors.items()))
        obj = cls.__new__(cls)
        obj.chars = cls._vocabulary(json.loads(metadata['codec']), weights['output'][1].shape[0])
        obj.convs = weights['convs']
        obj.lstms = weights['lstms']
        obj.output = weights['output']
        obj.dtype = obj.output[0].dtype
        obj.pool = nn.MaxPool2d(2, stride=2)
        mx.eval(tensors)
        return obj

    def forward_mlx(self, inputs, lengths, mark=None):
        x = mx.array(inputs.detach().cpu().numpy()).transpose(0, 2, 3, 1).astype(self.dtype)
        sizes = (lengths.cpu().long() // 8).clamp_min(1)
        valid = mx.array(sizes.numpy().astype(np.int32))[:, None]
        if mark:
            mark('MLX input', x, valid)
        for idx, (kernel, bias) in enumerate(self.convs):
            x = nn.relu(mx.conv2d(x, kernel, padding=(1, kernel.shape[2]//2)) + bias)
            if idx < 3:
                x = self.pool(x)
        # Kraken S_11 folds height into channels, with channel fastest.
        x = x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)
        if mark:
            mark('Convolutions + pooling', x)
        for i, (forward, backward) in enumerate(self.lstms, 1):
            x = mx.concatenate((_direction(x, valid, forward, False),
                                _direction(x, valid, backward, True)), axis=-1)
            if mark:
                mark(f'BiLSTM {i}', x)
        weight, bias = self.output
        logits = mx.addmm(bias, x, weight).astype(mx.float32)
        if mark:
            mark('Classifier', logits)
        return logits, sizes

    def decode(self, inputs, lengths, mark=None):
        logits, sizes = self.forward_mlx(inputs, lengths, mark)
        return greedy_ctc(logits, sizes.tolist(), self.chars, mark), sizes

    def __call__(self, inputs, lengths, mark=None):
        logits, sizes = self.forward_mlx(inputs, lengths, mark)
        result = torch.from_numpy(np.array(logits)).transpose(1, 2).unsqueeze(2)
        if mark:
            mark('Full logits to PyTorch')
        return result, sizes
