import unittest

from experiments.quality.units import classify_unit, units, windows
from fraktur_ocr.review import compare


def line(i, y, text='Hemden für Damen', region=3, alt=None, x=20):
    return dict(id=i, text=text, region=region, box=[x, y, x+170, y+20],
                **compare(alt if alt is not None else text, text),
                ctc={key: {'mean_entropy_bits': .03} for key in ('german_print','eynollah')})


def judge(group):
    decisions = {k: dict(choice='printed', probabilities={'printed': .98}) for k, _, _ in windows(group)}
    return list(classify_unit(group, decisions))


class TextUnits(unittest.TestCase):
    def test_region_continuity(self):
        page = dict(lines=[line(158, 10), line(159, 22, '—', 5), line(160, 34)])
        self.assertEqual([[l['id'] for l in g] for g in units(page)], [[158, 160], [159]])
        self.assertEqual([l['id'] for l in page['lines']], [158, 159, 160])
        page['lines'][1] = line(159, 22, 'Fig. 5', 5)
        self.assertEqual(len(units(page)), 3)
        page['lines'][1] = line(159, 22, 'Fig. 5', 5, x=400)
        self.assertEqual(len(units(page)), 2)

    def test_column_and_gap_boundaries(self):
        self.assertEqual(len(units(dict(lines=[line(1, 60), line(2, 0, x=300), line(3, 150)]))), 3)

    def test_window_overlap_does_not_duplicate_lines(self):
        rows = [line(i, 20*i) for i in range(33)]
        chunks = list(windows(rows))
        self.assertEqual([l for _, focus, _ in chunks for l in focus], rows)
        self.assertEqual(chunks[1][2]['focus_indices'], list(range(2, 13)))
        self.assertEqual(len(chunks[1][2]['rows']), 15)

    def test_footer_and_continuations(self):
        rows = [line(0, 0, 'Bezugsquellen für Seite 9 bis 15', alt='Bezugsquellen für Seite 9 bis 16'),
                line(1, 20, 'Schnitte und Musterzeichnungen'), line(2, 40, 'chen.')]
        for l in rows[:2]:
            l['ctc']['eynollah']['mean_entropy_bits'] = .16
        a, b, c = judge(rows)
        self.assertTrue(a['prose'] and not a['replace'])
        self.assertIn('digits', a['review'])
        self.assertTrue(b['replace'] and c['replace'])

    def test_no_inheritance_for_punctuation_or_isolated_ink(self):
        self.assertFalse(judge([line(1, 0, '—')])[0]['prose'])
        self.assertFalse(judge([line(1, 0)])[0]['replace'])
