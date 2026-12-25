import unittest

from experiments.quality.blocks import blocks, decide


def row(a, b=None, entropy=.02):
    b = a if b is None else b
    return dict(normalized=dict(german_print=a, eynollah=b), conflict=a != b,
                ctc={k: dict(mean_entropy_bits=entropy) for k in ('german_print','eynollah')})


class TestQuality(unittest.TestCase):
    def test_digit_mismatch_held_from_prose(self):
        rows = [row('Ein Muster'), row('in Größe 42', 'in Größe 47'), row('aus Seide')]
        printed = dict(choice='printed', probabilities={'printed': .95})
        flags = list(decide(rows, printed))
        self.assertTrue(flags[0]['replace'])
        self.assertTrue(flags[1]['search'])
        self.assertFalse(flags[1]['prose'])
        self.assertFalse(flags[1]['replace'])
        self.assertFalse(any(f['replace'] for f in decide(rows)))

    def test_noise_and_short_reference(self):
        self.assertFalse(next(decide([row('EE', entropy=.2)]))['search'])
        ref = next(decide([row('Fig. 42')]))
        self.assertTrue(ref['search'])
        self.assertFalse(ref['replace'])
        self.assertFalse(next(decide([row('')]))['search'])

    def test_chunk_boundaries_and_order(self):
        page = dict(source='page01.jpg', lines=[dict(row('Stoff'), id=i, region=1 if i < 13 else 2)
                                                for i in range(14)])
        result = list(blocks(page))
        self.assertEqual([len(rows) for _, rows, _ in result], [6, 7, 1])
        self.assertEqual([l for _, rows, _ in result for l in rows], page['lines'])
