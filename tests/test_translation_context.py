import unittest
from experiments.reading.context import packets
from experiments.reading.report import connect


def doc(texts, sheet=False):
    return dict(sheet=sheet, rows={str(i):{'text':s} for i,s in enumerate(texts)}, passages=[
        dict(address=f'page01.{i}', id=i, role='caption', text=s, lines=[i],
             paragraphs=[dict(text=s,lines=[i])]) for i,s in enumerate(texts)])


class ContextTests(unittest.TestCase):
    def test_byte_budget_and_isolation(self):
        pages={'page01':doc(['ÄÖÜ','Target']), 'page02':doc(['links']),
               'page04':doc(['other']), 'page05':doc(['sheet'],True)}
        rows=list(packets(pages,5))
        self.assertEqual(rows[1]['preceding'],'ÖÜ')
        self.assertEqual(rows[1]['following'],'links')
        self.assertEqual(rows[1]['target'],'Target')
        self.assertEqual(rows[2]['following'],'')
        self.assertEqual(rows[3]['preceding'],'')
        self.assertEqual(rows[4]['preceding'],'')
        self.assertIn('Abb.',rows[1]['glossary'])

    def test_inside_passage_legend(self):
        pages={'page01':doc(['See Fig. 9.']), 'page19':doc(['Fig. 8.','Fig. 9.'],True)}
        sheet=pages['page19']['passages']
        sheet[0]['lines'].append(1)
        sheet[0]['text']+=' '+sheet.pop()['text']
        connect(pages)
        ref=pages['page01']['passages'][0]['references'][0]
        self.assertEqual(ref['targets'],{'page19.0':[1]})
