import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jsonschema
import numpy as np

from fraktur_ocr import bonn
from fraktur_ocr.alto import render
from fraktur_ocr.batch import WEIGHTS, configuration, signature
from fraktur_ocr.review import compare, report


class BonnTests(unittest.TestCase):
    def test_levels(self):
        flat = np.array([[120, 140]], np.uint8)
        np.testing.assert_array_equal(bonn.levels(flat), flat)
        raw = np.array([[10]*50 + [60]*30 + [110]*19 + [255]], np.uint8)
        self.assertEqual(list(np.asarray(bonn.levels(raw))[0, [0, 50, 80, 99]]), [0, 127, 255, 255])

    def test_review_only(self):
        schema = json.loads(Path('schemas/page-v1.schema.json').read_text())
        rows = [dict(id=i, region=1, box=[0, i, 2, i+1], text=b, **compare(a, b),
                     ctc=dict(german_print=None, eynollah=None))
                for i, (a, b) in enumerate([('ſ', 's'), ('12', '13')])]
        page = dict(schema_version=1, source='scan', width=2, height=2, page_number=1,
                    coordinates='pixels:top-left:xyxy-exclusive', segmentation='baseline',
                    lines=rows, conflict_ids=[1], text_source='eynollah')
        before = deepcopy(page)
        jsonschema.validate(before, schema)
        lines = [(1, r['box'], None, np.full((1, 2), r['id'], np.uint8)) for r in rows]

        def reader(crops):
            self.assertEqual([im.getpixel((0, 0)) for im in crops], [1])
            return [('<ſ>', dict(frames=1, mean_entropy_bits=0, max_entropy_bits=0,
                                runner_up_ratio=None, alternatives=[]))]

        readers = {d: (dict(source_sha256=h, weights_sha256='a'*64), reader) for d, h in bonn.SOURCES.items()}
        bonn.annotate(page, lines, readers)
        jsonschema.validate(page, schema)
        self.assertEqual(render(page), render(before))
        self.assertIn('&lt;ſ&gt;', report('test', rows, lines))
        self.assertEqual(set(rows[1]['bonn']), set(bonn.SOURCES))
        self.assertEqual(rows[1]['bonn']['2024-09-24']['normalized'], '<s>')
        del rows[1]['bonn']
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(page, schema)
        del page['bonn']
        self.assertEqual(before, page)
        bonn.annotate(dict(lines=rows[:1]), lines[:1], readers)  # no reader calls

    @unittest.skipUnless(all(Path(f).exists() for f in WEIGHTS), 'production models required')
    def test_batch_config(self):
        parser = argparse.ArgumentParser()
        bonn.option(parser)
        args = parser.parse_args([])
        self.assertIsNone(args.bonn)
        args.segmentation, args.dpi, args.text_source = 'auto', 300, 'eynollah'
        args.no_review, args.ctc_threads = False, 2
        seen = {signature(configuration(args))}
        with TemporaryDirectory(dir='tmp') as folder:
            parser.parse_args(['--bonn', folder], namespace=args)
            with self.assertRaises(FileNotFoundError):
                configuration(args)
            for path in bonn.paths(args.bonn).values():
                path.write_bytes(b'one')
            seen.add(signature(configuration(args)))
            for path in bonn.paths(args.bonn).values():
                path.write_bytes(b'two')
                seen.add(signature(configuration(args)))
        self.assertEqual(len(seen), 4)

    @unittest.skipUnless(
        all(p.exists() for p in bonn.paths(Path('tmp/bonn/models')).values()) and
        Path('tmp/binphase/raw').exists() and Path('tmp/flow/cg/2025-05-14/scores.json').exists(),
        'export and frozen Phase C / M4 artifacts required')
    def test_real_ports(self):
        from experiments.bonn.parity import run
        run(Path('tmp/flow/cg'), Path('tmp/bonn/models'), 4)
