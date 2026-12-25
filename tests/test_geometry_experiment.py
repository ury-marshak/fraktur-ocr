import unittest

import numpy as np
from PIL import Image

from experiments.geometry.report import geometry, levels, rings


class GeometryExperiment(unittest.TestCase):
    def test_levels_only(self):
        im = Image.frombytes('L', (3, 1), bytes([10, 60, 110]))
        adjusted, endpoints = levels(im)
        self.assertEqual(endpoints, [10, 110])
        self.assertEqual(adjusted.tobytes(), bytes([0, 128, 255]))
        self.assertEqual(im.tobytes(), bytes([10, 60, 110]))
        self.assertEqual(levels(Image.new('RGB', (3, 3), 'gray'))[1], [0, 255])

    def test_recovered_strip_does_not_claim_rejected_line(self):
        labels = np.zeros((40, 60), 'H')
        labels[4:34, 4:56] = 7
        cc = np.zeros_like(labels, dtype='i')
        cc[5:10, 5:55] = 1
        cc[26:32, 5:55] = 2
        rows = [dict(view=1, local_region=7, components=[1], box=[110, 10, 210, 20])]
        x, y, box, masks = geometry(rows, dict(labels=labels, cc=cc), dict(left=100, right=220), 80)
        self.assertEqual((x, y), (108, 8))
        self.assertEqual(box, rows[0]['box'])
        self.assertEqual([m[15-y, 160-x] for m in masks], [1, 1, 1, 1])
        self.assertEqual([m[57-y, 160-x] for m in masks], [0, 0, 1, 0])

    def test_hole_is_preserved(self):
        m = np.ones((30, 30), 'B')
        m[10:20, 10:20] = 0
        self.assertEqual(len(rings(m, 12, 10)), 2)
