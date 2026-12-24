import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from fraktur_ocr.batch import location, route, run


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir='tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.args = SimpleNamespace(output=self.root / 'out', inputs=[self.root], force=False,
                                    ctc_threads=8, dpi=300, text_source='eynollah', segmentation='auto')
        self.config = dict(version=1, review=True)
        self.factory = Mock()
        self.factory.return_value.recognize.return_value = (dict(conflict_ids=[]), [])
        self.source = self.image('one/page.jpg')

    def image(self, name):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        Image.new('L', (20, 30), 255).save(path)
        return path

    @staticmethod
    def export(folder, page, lines, review):
        (folder / 'lines.json').write_text(json.dumps(page))
        (folder / 'alto.xml').write_text('<alto/>')
        if review:
            (folder / 'review.html').write_text('OK')

    def batch(self):
        return run(self.args, self.config, self.factory, self.export)

    def events(self):
        return [json.loads(line) for line in (self.args.output / 'manifest.jsonl').read_text().splitlines()]

    def test_resume_and_reprocess(self):
        self.image('two/page.jpg')
        self.assertEqual(self.batch(), 0)
        self.assertEqual(self.factory.call_count, 1)
        self.assertEqual(self.factory.return_value.recognize.call_count, 2)
        self.assertEqual(len({e['directory'] for e in self.events()}), 2)
        self.assertEqual(self.batch(), 0)
        self.assertEqual(self.factory.call_count, 1)
        folder = self.args.output / location(self.source, 1)
        (folder / 'alto.xml').write_text('damaged')
        self.batch()
        self.assertEqual([e['status'] for e in self.events()[-2:]], ['done', 'skipped'])
        Image.new('L', (20, 30), 0).save(self.source)
        self.batch()
        self.assertEqual(self.events()[-2]['status'], 'done')
        self.config.update(version=2, review=False)
        self.batch()
        self.assertFalse((folder / 'review.html').exists())
        self.assertEqual([e['status'] for e in self.events()[-2:]], ['done', 'done'])
        self.args.force = True
        self.batch()
        self.assertEqual(self.events()[-1]['status'], 'done')

    def test_bad_input_and_partial_output(self):
        (self.root / 'broken.jpg').write_bytes(b'')
        self.assertEqual(self.batch(), 1)
        self.assertEqual([e['status'] for e in self.events()], ['failed', 'done'])
        (self.root / 'broken.jpg').unlink()
        self.config['version'] += 1
        self.assertEqual(run(self.args, self.config, self.factory, Mock(side_effect=OSError('disk full'))), 1)
        self.assertIn('disk full', self.events()[-1]['error'])
        self.assertEqual(self.batch(), 0)
        self.assertEqual(self.events()[-1]['status'], 'done')

    def test_page_routing(self):
        self.assertEqual(route(9233, 6299, 'auto'), 'quarters')
        self.assertEqual(route(6371, 4743, 'auto'), 'simple')
        self.assertEqual(route(9233, 12000, 'auto'), 'simple')
        self.assertEqual(route(4650, 3150, 'auto', 150), 'quarters')
        self.assertEqual(route(9233, 6299, 'simple'), 'simple')
