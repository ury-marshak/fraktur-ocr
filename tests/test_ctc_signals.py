import math
from pathlib import Path
import unittest

import numpy as np

from fraktur_ocr.recognition.ctc import analyze, combine, rust_module
from fraktur_ocr.review import beam_details


@unittest.skipUnless(Path('tmp/port/eynollah_ctc.so').exists(), 'build Rust CTC first')
class SignalTests(unittest.TestCase):
    def test_lengths_entropy_and_ratios(self):
        probs = np.array([[[.75, .25], [0, 1]], [[.5, .5], [1, 0]]], dtype='f')
        for workers in (1, 2):
            decoder = rust_module().Decoder(['a', ''], workers)
            a, b = analyze(decoder, probs, [1, 2])
            text, stats = combine([a])
            self.assertEqual(text, 'a')
            self.assertAlmostEqual(stats['mean_entropy_bits'], .811278124)
            self.assertAlmostEqual(stats['runner_up_ratio'], 1/3, places=6)
            self.assertAlmostEqual(stats['alternatives'][0]['log_gap'], math.log(3), places=6)
            self.assertEqual(stats['alternatives'][0]['text'], '')
            self.assertEqual(b['mean_entropy_bits'], .5)
            self.assertEqual(b['max_entropy_bits'], 1)
            for bad in ([1], [0, 2], [3, 1]):
                with self.assertRaises(ValueError):
                    decoder.analyze(probs, bad)

    def test_prefix_sum_and_distinct_renderings(self):
        decoder = rust_module().Decoder(['a', ''], 1)
        probs = np.array([[[.45, .55], [.45, .55]]], dtype='f')
        piece, = analyze(decoder, probs)
        text, stats = combine([piece])
        self.assertEqual([text], decoder.decode(probs))
        self.assertEqual(text, 'a')
        self.assertAlmostEqual(stats['runner_up_ratio'], .3025 / .6975, places=6)
        decoder = rust_module().Decoder(['', 'a', ''], 1)
        piece, = analyze(decoder, np.array([[[.4, .2, .4]]], dtype='f'))
        self.assertEqual([t for t, _ in piece['paths']], ['', 'a'])


class CombinationTests(unittest.TestCase):
    def test_split_line(self):
        pieces = [dict(frames=1, mean_entropy_bits=1, max_entropy_bits=1,
                       paths=[('A', 1), ('B', .5)]),
                  dict(frames=3, mean_entropy_bits=0, max_entropy_bits=0,
                       paths=[('C', 1), ('<D>', .75)])]
        text, stats = combine(pieces)
        self.assertEqual(text, 'A C')
        self.assertEqual(stats['mean_entropy_bits'], .25)
        self.assertEqual(stats['max_entropy_bits'], 1)
        self.assertEqual([(a['text'], a['score_ratio']) for a in stats['alternatives']],
                         [('A <D>', .75), ('B C', .5), ('B <D>', .375)])
        self.assertIn('A &lt;D&gt;', beam_details(stats))
        self.assertNotIn('<D>', beam_details(stats))
