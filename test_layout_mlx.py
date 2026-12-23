"""Compare the FP32 port against both original segmentation engines on real tiles."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from eynollah_lines import cpu_tile
from layout_regions import runtime


@unittest.skipUnless(all(Path(f'models/eynollah-{kind}.{fmt}').is_file()
                         for kind in ('main', 'textline') for fmt in ('onnx', 'safetensors')),
                     'requires the ONNX models and export_layout_mlx.py outputs')
class LayoutTest(unittest.TestCase):
    def test_probabilities(self):
        from mlx_layout import LayoutNetwork
        gray = cv2.imread('annoshow-plus.jpeg', 0)
        for kind, width in [('textline', 2000), ('main', 1200)]:
            with self.subTest(kind=kind):
                net = LayoutNetwork(kind)
                h, w = net.size
                scaled = cv2.resize(gray, (width, round(gray.shape[0]*width/gray.shape[1])),
                                    interpolation=cv2.INTER_AREA)
                tile = cv2.cvtColor(scaled[:h, :w], cv2.COLOR_GRAY2RGB).astype('f') / 255
                if kind == 'textline':
                    expected = cpu_tile(tile)
                else:
                    ort = runtime()
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 5
                    model = ort.InferenceSession('models/eynollah-main.onnx', opts,
                                                 providers=['CPUExecutionProvider'])
                    expected = model.run(None, {model.get_inputs()[0].name: tile[None]})[0][0]
                actual = net(tile)
                np.testing.assert_allclose(actual.sum(-1), 1, atol=1e-5)
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
