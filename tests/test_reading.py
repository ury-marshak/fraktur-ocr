import unittest

from experiments.reading.prepare import boundary, queue
from experiments.reading.assemble import apply_ledger, assemble
from experiments.reading.report import paragraphs, references


def line(i, text, unit='R1'):
    return dict(id=i, text=text, unit=unit, review=[], box=[1, 2, 3, 4])


class PhaseM(unittest.TestCase):
    def test_break_rules(self):
        self.assertEqual(boundary('Trag⸗', 'unterrock.'), 'fuse')
        self.assertEqual(boundary('Ober-', 'und Unterärmel'), 'space')
        self.assertEqual(boundary('Abb.', '7.'), 'space')
        self.assertEqual(boundary('1-', '2 cm'), 'space')

    def test_held_line_interrupts_flow(self):
        rows = {0: line(0, 'Rock-'), 2: line(2, 'teil')}
        _, plan = queue(rows, [[0], [2]])
        self.assertFalse(plan['edges'])

    def test_displaced_wrap_preserves_intervening_caption(self):
        rows = [line(0, 'aus⸗'), line(1, 'Abb. 4.', 'R2'), line(2, 'gestattet', 'R3')]
        plan = dict(rows={str(l['id']):l for l in rows}, runs=[[0],[1],[2]],
                    edges=[dict(left=0, right=2, skipped=1, action='ask', key='j')])
        answers = {'j': dict(choice='fuse', probabilities=dict(fuse=.78, hyphen=.16))}
        out = assemble(plan, answers)
        self.assertEqual([p['text'] for p in out], ['ausgestattet','Abb. 4.'])
        self.assertEqual(out[0]['lines'], [0,2])

    def test_digit_vote_is_not_automatic_correction(self):
        row = line(3, 'Abb. 1.')
        plan = dict(rows={'3':row}, numbers={'3':'question'})
        decisions = {'question':dict(choice='german_print')}
        apply_ledger(plan, {}, 'scan', decisions)
        self.assertEqual((row['text'],row['status']), ('Abb. 1.','uncertain'))
        ledger = dict(source_sha256='scan', lines={'3':dict(original=row['text'],box=row['box'],
                                                            reading='Abb. 7.',status='amended')})
        with self.assertRaises(ValueError):
            apply_ledger(plan, ledger, 'wrong', decisions)
        apply_ledger(plan, ledger, 'scan', decisions)
        self.assertEqual(row['text'], 'Abb. 7.')
        with self.assertRaises(ValueError):
            apply_ledger(plan, ledger, 'scan', decisions)

    def test_two_items_share_one_line(self):
        rows = {'1':line(1,'Hemd. — Nr. 2.'),'2':line(2,'Bluse.')}
        parts = list(paragraphs(dict(text='Hemd. — Nr. 2. Bluse.',lines=[1,2]), rows))
        self.assertEqual([p['lines'] for p in parts], [[1],[1,2]])
        self.assertEqual(parts[1]['text'], '— Nr. 2. Bluse.')

    def test_reference_namespaces(self):
        refs = list(references('Nr. 1. Zuschneidebogen Nr. 41, Fig. 44–45. Abb. 7.'))
        self.assertEqual([r['type'] for r in refs], ['item','sheet','Fig','Abb'])
        self.assertEqual(refs[2]['numbers'], [44,45])
