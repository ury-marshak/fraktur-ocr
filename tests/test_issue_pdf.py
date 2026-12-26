import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import pypdfium2 as pdfium

from fraktur_ocr.alto import render
from issue_pdf import build, checksum, read_alto, transcription


class IssuePDFTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = []
        with (self.root / 'manifest.jsonl').open('w') as log:
            for i, size in enumerate(((600, 900), (1200, 600))):
                scan = self.root / f'page{i}.jpg'
                Image.new('L', size, 'white').save(scan)
                self.images.append(scan)
                folder = self.root / str(i)
                folder.mkdir()
                xml = folder / 'alto.xml'
                self.page = dict(width=size[0], height=size[1], source=str(scan), page_number=1,
                                 text_source='eynollah', lines=[] if i else [dict(
                                     region=1, box=[75, 90, 550, 130], text='Wäſche & Büro')])
                xml.write_text(render(self.page), encoding='utf-8')
                (folder / 'complete.json').write_text(json.dumps(dict(outputs={'alto.xml': checksum(xml)})))
                event = dict(source=str(scan.resolve()), page_number=1, status='skipped',
                             directory=str(i), source_sha256=checksum(scan))
                print(json.dumps(event), file=log)

    def test_original_stream_and_text(self):
        for visible in (False, True):
            output = self.root / 'issue.pdf'
            build(self.root, self.images, output, 'Vera.ttf', diagnostic=visible)
            for src in self.images:
                self.assertIn(src.read_bytes(), output.read_bytes())
            with pdfium.PdfDocument(output) as doc:
                self.assertEqual(len(doc), 2)
                self.assertEqual(doc[1].get_size(), (288, 144))
                page = doc[0]
                self.assertEqual(page.get_textpage().get_text_bounded(), 'Wäsche & Büro')
                self.assertEqual(page.render().to_pil().convert('L').getextrema()[0] < 255, visible)
                self.assertEqual(doc[1].get_textpage().get_text_bounded(), '')

    def test_reject_changed_source(self):
        output = self.root / 'issue.pdf'
        output.write_bytes(b'previous')
        self.images[-1].write_bytes(b'changed')
        with self.assertRaises(ValueError):
            build(self.root, self.images, output, 'Vera.ttf')
        self.assertEqual(output.read_bytes(), b'previous')

    def test_bounds_and_spelling(self):
        self.assertEqual(transcription('Wäſche⸗', True), 'Wäſche⸗')
        self.assertEqual(transcription('Wäſche⸗', False), 'Wäsche-')
        self.page['lines'] = [dict(region=1, box=[1, 8, 2200, 50], text='A')]
        bad = self.root / 'bad.xml'
        bad.write_text(render(self.page))
        with self.assertRaises(ValueError):
            read_alto(bad)
