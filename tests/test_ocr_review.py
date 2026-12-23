import csv
import unittest
from pathlib import Path

from fraktur_ocr.review import compare, highlighted, normalize


class ReviewTest(unittest.TestCase):
    def test_conventions(self):
        a = '  Floſſingarn\t7 — 11.  2 ½ Jagd⸗'
        b = 'Flossingarn 7--11. 2½ Jagd-'
        row = compare(a, b)
        self.assertEqual(row['raw'], dict(german_print=a, eynollah=b))
        self.assertFalse(row['conflict'])
        self.assertEqual(normalize(a), 'Flossingarn 7—11. 2½ Jagd-')
        self.assertEqual(normalize('A — 3, 4 — B, 5 - 6'), 'A — 3, 4 — B, 5 - 6')

    def test_preserve_real_conflicts(self):
        row = compare('Floſſingarn', 'Flossgarn')
        self.assertEqual(row['edits'], [{'german_print': [5, 7], 'eynollah': [5, 5]}])
        self.assertIn('<mark>∅</mark>', highlighted(row, 'eynollah'))
        self.assertTrue(compare('7—11', '7 — 12')['conflict'])
        self.assertTrue(compare('', 'x')['conflict'])
        self.assertEqual(highlighted(compare('<a>', '<a>'), 'eynollah'), '&lt;a&gt;')

    @unittest.skipUnless(Path('tmp/phaseC/lines.tsv').exists(), 'local Phase C results required')
    def test_replay(self):
        from rapidfuzz.distance import Levenshtein
        with open('tmp/phaseC/lines.tsv') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        pairs = [compare(r['German Print MLX'], r['Nearest']) for r in rows]
        self.assertEqual(len(rows), 190)
        self.assertEqual(sum(p['conflict'] for p in pairs), 35)
        for model, expected in [('german_print', 38), ('eynollah', 34)]:
            self.assertEqual(sum(Levenshtein.distance(normalize(r['text']), p['normalized'][model])
                                 for r, p in zip(rows, pairs, strict=True)), expected)
