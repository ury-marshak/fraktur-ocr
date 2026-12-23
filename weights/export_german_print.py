"""Convert German Print or Digitue to native MLX tensors and verify both round trips."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from kraken.tasks import RecognitionTaskModel
from fraktur_ocr.recognition.mlx_german_print import GermanPrint


def main():
    mx.disable_compile()
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['german_print', 'digitue'], default='german_print')
    name = parser.parse_args().model
    source = Path(f'models/{name}_best.mlmodel')
    net = RecognitionTaskModel.load_model(str(source)).net.eval()
    metadata = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'codec': json.dumps(net.codec.c2l, ensure_ascii=False), 'vgsl': net.spec,
                'one_channel_mode': net.one_channel_mode}
    for bits in (32, 16):
        model = GermanPrint(net, f'float{bits}')
        path = source.with_name(f'{name}_fp{bits}.safetensors')
        model.save(path, metadata)
        restored = GermanPrint.load(path).tensors()
        original = model.tensors()
        assert original.keys() == restored.keys()
        for k, v in original.items():
            assert restored[k].dtype == v.dtype and np.array_equal(np.asarray(v),np.asarray(restored[k])), k
        print(path, path.stat().st_size, 'bytes;', len(original), 'tensors verified')


if __name__ == '__main__':
    main()
