"""Export the general 20250930 inference weights, not the training graph."""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

SOURCE = Path('models/models_eynollah/model_eynollah_ocr_cnnrnn_20250930')
DEST = Path('models/eynollah-general.safetensors')


def convert(weights):
    def take(name, fields):
        return [weights.pop(f'{name}/{field}:0') for field in fields.split()]

    def norm(i):
        gamma, beta, mean, var = take(f'bn{i}', 'gamma beta moving_mean moving_variance')
        scale = gamma / np.sqrt(var + .001)
        return scale, beta - mean * scale

    out = {}
    for i in range(8):
        kernel, bias = take('conv2d' + (f'_{i}' if i else ''), 'kernel bias')
        scale, shift = norm(i + 1)
        # Fold frozen batch normalization; MLX expects OHWI rather than HWIO.
        out[f'conv{i}.w'] = (kernel * scale).transpose(3, 0, 1, 2)
        out[f'conv{i}.b'] = bias * scale + shift
    for i in range(4):
        suffix = f'_{i}' if i else ''
        for direction in ('forward', 'backward'):
            name = f'bidirectional{suffix}/{direction}_lstm{suffix}/lstm_cell'
            w, recurrent, bias = take(name, 'kernel recurrent_kernel bias')
            key = f'lstm{i}.{direction}'
            out[key+'.w'], out[key+'.r'], out[key+'.b'] = w, recurrent, bias
    kernel, out['time.b'] = take('conv1d', 'kernel bias')
    out['time.w'] = kernel[0].T
    out['scale'], out['shift'] = norm(9)
    out['dense.w'], out['dense.b'] = take('dense2', 'kernel bias')
    if weights or kernel.shape != (1, 64, 280) or out['dense.w'].shape != (1024, 1478):
        raise ValueError('Unexpected Eynollah checkpoint')
    chars = json.loads((SOURCE.parent/'characters_org.txt').read_text())
    if len(chars) != 1475:
        raise ValueError('Unexpected vocabulary')
    tensors = {k: mx.array(np.ascontiguousarray(v)) for k, v in out.items()}
    mx.save_safetensors(str(DEST), tensors, metadata={'chars': json.dumps(['', *chars, '', ''])})
    loaded = mx.load(str(DEST))
    for name, value in out.items():
        np.testing.assert_array_equal(loaded[name], value)
    print(DEST, len(out), 'verified tensors')


if __name__ == '__main__':
    import sys
    sys.path.insert(0, 'tmp/expC/cnn/deps')
    import tensorflow as tf
    model = tf.saved_model.load(str(SOURCE))
    convert({v.name: v.numpy() for v in model.variables})
