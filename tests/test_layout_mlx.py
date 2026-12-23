"""Compare the FP32 port against both original segmentation engines on real tiles."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from fraktur_ocr.layout.tiles import blended_scores, cpu_tile
from fraktur_ocr.layout.masks import runtime


class TileTest(unittest.TestCase):
    def test_resize_and_skip(self):
        import mlx.core as mx
        from fraktur_ocr.layout.decoder import UPSAMPLE, resize2x
        rng = np.random.default_rng(42)
        for h, w, c, s in [(1, 1, 2, 1), (3, 7, 64, 3), (6, 5, 128, 128)]:
            x = mx.array(rng.standard_normal((2, h, w, c), dtype=np.float32))
            skip = mx.array(rng.standard_normal((2, 2*h, 2*w, s), dtype=np.float32))
            up = UPSAMPLE(x)
            np.testing.assert_array_equal(resize2x(x), up)
            np.testing.assert_array_equal(resize2x(x, skip), mx.concatenate([up, skip], axis=-1))
        with self.assertRaises(ValueError):
            resize2x(x, skip[:, 1:])

    def test_partial_batch(self):
        class Predictor:
            def __init__(self):
                self.sizes = []

            def __call__(self, tile):
                return tile[:, :, :2]

            def batch(self, tiles):
                self.sizes.append(len(tiles))
                return tiles[:, :, :, :2]

        gray = np.arange(20*21, dtype=np.uint8).reshape(20, 21)
        predictor = Predictor()
        single = blended_scores(gray, (12, 12), predictor)
        batched = blended_scores(gray, (12, 12), predictor, 3)
        self.assertEqual(predictor.sizes, [3, 1])
        np.testing.assert_array_equal(single, batched)
        np.testing.assert_allclose(single[:, :, 0], gray / 255, atol=2e-7)
        with self.assertRaises(ValueError):
            blended_scores(gray, (12, 12), predictor, 0)


@unittest.skipUnless(all(Path(f'models/eynollah-{kind}.{fmt}').is_file()
                         for kind in ('main', 'textline') for fmt in ('onnx', 'safetensors')),
                     'requires the ONNX models and weights.export_layout outputs')
class LayoutTest(unittest.TestCase):
    def test_probabilities(self):
        from fraktur_ocr.layout.network import LayoutNetwork
        gray = cv2.imread('examples/annoshow-plus.jpeg', 0)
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
                from fraktur_ocr.layout.decoder import FusedLayout
                fused = FusedLayout(kind, 'E3')
                np.testing.assert_array_equal(fused(tile), actual)
                fused = FusedLayout(kind, 'E5')
                np.testing.assert_allclose(fused(tile), actual, atol=2e-6, rtol=0)
                np.testing.assert_allclose(actual.sum(-1), 1, atol=1e-5)
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
