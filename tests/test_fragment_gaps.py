import unittest

import numpy as np

from fraktur_ocr.layout.crops import components


class FragmentGapTest(unittest.TestCase):
    def groups(self, rectangles, scale=1):
        mask = np.zeros((60, 2000), 'B')
        for x, y, w, h in rectangles:
            mask[y:y+h, x:x+w] = 1
        mask = mask.repeat(scale, 0).repeat(scale, 1)
        _, _, groups = components(mask, np.ones_like(mask))
        return sorted(len(ids) for _, ids in groups)

    def test_wrapped_page10(self):
        # Same B3 region. Join the two fragments on the right only.
        self.assertEqual(self.groups([(193, 5, 103, 19), (1743, 5, 87, 18),
                                      (1832, 6, 89, 19)]), [1, 2])

    def test_column_gap(self):
        self.assertEqual(self.groups([(181, 12, 860, 30), (1078, 2, 843, 35)]), [1, 1])

    def test_short_fragments_and_word_spacing(self):
        for scale in (1, 2):
            self.assertEqual(self.groups([(5, 0, 40, 12), (65, 1, 55, 12),
                                          (168, 0, 25, 12)], scale), [1, 2])
            self.assertEqual(self.groups([(5, 0, 300, 18), (316, 1, 220, 18)], scale), [2])

    def test_spanning_heading_then_wrapped_columns(self):
        mask = np.zeros((180, 400), 'B')
        mask[0:14, 20:380] = 1
        for n in range(6):
            y = 22 + n*22
            width = 180 if n == 0 else 65
            mask[y:y+14, 5:5+width] = 1
            mask[y:y+14, 395-width:395] = 1
        _, stats, groups = components(mask, np.ones_like(mask))
        self.assertEqual([stats[ids[0], 0] for _, ids in groups],
                         [20] + [5]*6 + [215] + [330]*5)
