import unittest
from PIL import Image

from experiments.orientation.pilot import TURNS, native_box


class OrientationTests(unittest.TestCase):
    def test_exclusive_boundaries(self):
        src = Image.frombytes('L', (7, 4), bytes(range(28)))
        for k, op in enumerate(TURNS):
            view = src.transpose(op) if k else src
            w, h = view.size
            for box in ((0, 0, w, h), (0, 0, 1, 1), (w-1, h-1, w, h), (1, 2, 4, 3)):
                native = native_box(box, src.size, k)
                patch = src.crop(native)
                self.assertEqual(patch.transpose(op) if k else patch, view.crop(box))
                self.assertEqual(native_box(native, view.size, (-k) % 4), box)
