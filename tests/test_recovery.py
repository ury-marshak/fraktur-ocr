import unittest

import numpy as np

from fraktur_ocr.layout.recovery import merge, windows


def row(x, y, right, bottom):
    return (1, (x, y, right, bottom), object(), object())


class RecoveryTest(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(windows(100, 'simple'), [(0, 60), (40, 100)])
        self.assertEqual(windows(100, 'quarters'), [(0, 40), (20, 60), (40, 80), (60, 100)])
        self.assertEqual(windows(999, 'quarters')[-1][-1], 999)

    def test_seam_and_nested_fragments(self):
        base = [row(200, 30, 580, 60)]
        lines = [row(200, 30, 400, 60), row(200, 80, 599, 115)]
        self.assertEqual(merge(base, [(0, 600, lines)], 1000), base)

    def test_offsets_order_and_crop_identity(self):
        base = [row(420, y, 590, y+30) for y in (0, 80, 160)]
        a, b = row(20, 40, 190, 70), row(20, 120, 190, 150)
        strips = [(0, 600, [row(420, 40, 550, 70)]), (400, 1000, [a, b])]
        result = merge(base, strips, 1000)
        self.assertEqual(result[::2], base)
        self.assertEqual(result[1][1], (420, 40, 590, 70))
        self.assertEqual(result[1][2:], a[2:])
        self.assertEqual(result[3][2:], b[2:])

    def test_pattern_priority_and_guard(self):
        base = [row(10, 0, 350, 65)]
        strips = [(0, 400, [row(10, 0, 350, 30), row(10, 35, 350, 65)])]
        self.assertEqual(merge(base, strips, 1000), base)
        self.assertEqual(len(merge(base, strips, 1000, prefer_strips=True)), 2)
        self.assertEqual(merge([], strips, 1000, gray=np.zeros((100, 1000))), [])
