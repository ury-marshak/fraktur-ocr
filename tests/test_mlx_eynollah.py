"""Local tests for the exported checkpoint, native decoder and paired page outputs."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(Path('models/eynollah-general.safetensors').exists() and
                     Path('tmp/port/eynollah_ctc.so').exists(), 'export and build the MLX backend first')
class DecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fraktur_ocr.recognition.mlx_eynollah import Eynollah
        cls.engine = Eynollah()

    def test_repeats_and_blank(self):
        chars = self.engine.chars
        a = chars.index('a')
        blank = len(chars) - 1
        probs = np.zeros((2, 4, len(chars)), np.float32)
        probs[0, range(4), [a, a, blank, a]] = 1
        probs[1, :, blank] = 1
        self.assertEqual(list(self.engine.decode(probs)), ['aa', ''])

    def test_merge_beam_paths(self):
        # Greedy chooses two blanks, but paths for 'a' sum to .6975.
        chars = self.engine.chars
        probs = np.zeros((1, 2, len(chars)), np.float32)
        probs[:, :, -1] = .55
        probs[:, :, chars.index('a')] = .45
        self.assertEqual(list(self.engine.decode(probs)), ['a'])


@unittest.skipUnless(Path('tmp/port/eynollah_ctc.so').exists(), 'build the Rust extension first')
class RustDecoderTest(unittest.TestCase):
    def test_validation(self):
        from fraktur_ocr.recognition.mlx_eynollah import make_decoder
        with self.assertRaises(ValueError):
            make_decoder(['a', ''], threads=0)
        decode = make_decoder(['a', ''], threads=1)
        self.assertEqual(decode(np.empty((0, 3, 2), np.float32)), [])
        for shape in [(2, 0, 2), (2, 2, 3)]:
            with self.assertRaises(ValueError):
                decode(np.zeros(shape, np.float32))
        with self.assertRaises(ValueError):
            decode(np.zeros((3, 6, 2), np.float32)[:, ::2])

    def test_ties_and_parallel_order(self):
        from fraktur_ocr.recognition.mlx_eynollah import make_decoder
        digest = hashlib.sha256()
        rng = np.random.default_rng(32)
        for n in (2, 3, 5, 12, 20):
            vocab = [chr(65+i) for i in range(n-1)] + ['']
            # Quantization forces ties, including across the top-11 cutoff.
            probs = rng.integers(0, 3, (500, 10, n)).astype('f')
            probs[:, :, -1] += (probs.sum(-1) == 0)
            probs /= probs.sum(-1, keepdims=True)
            expected = make_decoder(vocab, threads=1)(probs)
            digest.update(json.dumps(expected).encode())
            self.assertEqual(make_decoder(vocab, threads=4)(probs), expected)
        # Frozen pre-port results, including tied paths.
        self.assertEqual(digest.hexdigest(), '43d38098ded731221a66974393d51357899550f7724464507c803fc5c9703f33')


class ParityTest(unittest.TestCase):
    def test_1912_page(self):
        paths = [Path('tmp/port') / backend / '1912-07_page09/lines.json'
                 for backend in ('tensorflow', 'mlx-fp32', 'mlx')]
        if not all(path.exists() for path in paths):
            self.skipTest('run all three 1912 page checks first')
        tf, fp32, fp16 = [json.loads(path.read_text()) for path in paths]
        self.assertEqual(len(tf['lines']), 205)
        for page in (fp32, fp16):
            self.assertEqual(tf['conflict_ids'], page['conflict_ids'])
            changed = [a['id'] for a, b in zip(tf['lines'], page['lines'], strict=True) if a != b]
            # FP16 can drop the duplicate period on the ambiguous short caption.
            self.assertIn(changed, ([], [158]) if page is fp16 else ([],))
            if changed:
                self.assertEqual(page['lines'][158]['raw']['eynollah'], 'Nr. W 989, in')
                self.assertEqual(tf['lines'][158]['raw']['eynollah'], 'Nr.. W 989, in')

    def test_rust_baseline_1912(self):
        for backend in ('mlx', 'mlx-fp32'):
            with self.subTest(backend=backend):
                paths = [Path('tmp/port') / (prefix + backend) / '1912-07_page09/lines.json'
                         for prefix in ('', 'rust-')]
                if not all(path.exists() for path in paths):
                    self.skipTest('run the baseline and Rust page checks first')
                baseline, rust = [json.loads(path.read_text()) for path in paths]
                self.assertEqual(rust['ctc_decoder'], 'rust')
                self.assertEqual(baseline['lines'], rust['lines'])
                self.assertEqual(baseline['conflict_ids'], rust['conflict_ids'])
