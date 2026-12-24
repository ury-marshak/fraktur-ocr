import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pypdfium2 as pdfium
from PIL import Image

from fraktur_ocr.sources import discover


class SourcesTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(dir='.')
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.output = self.root / 'output'

    def test_recursive_order_dedup_and_exclusions(self):
        files = ['z.JPEG', 'a/b.PNG', 'a/a.jpg', 'c.tif', '.hidden/x.png', 'output/sub/x.png']
        for name in files:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (4, 2)).save(path)
        (self.root / 'notes.txt').write_text('ignored')
        roots = [self.root.relative_to(Path.cwd()), self.root / 'a', self.root / 'z.JPEG', self.output]
        pages = list(discover(roots, exclude=self.output))
        expected = [self.root / name for name in ['a/a.jpg', 'a/b.PNG', 'c.tif', 'z.JPEG']]
        self.assertEqual([(p.source, p.page_number, p.error) for p in pages],
                         [(path, 1, None) for path in expected])
        self.assertEqual([p.materialize(self.output, 72) for p in pages], expected)

    def test_pdf_lazy_render_and_dpi(self):
        path = self.root / 'book.PDF'
        with pdfium.PdfDocument.new() as document:
            document.new_page(72, 144).close()
            document.new_page(108, 72).close()
            document.save(path)
        with patch.object(pdfium.PdfPage, 'render', side_effect=AssertionError):
            pages = list(discover([path]))
        self.assertEqual([(p.source, p.page_number, p.error) for p in pages],
                         [(path, 1, None), (path, 2, None)])
        second = pages[1].materialize(self.output, 144)
        first = pages[0].materialize(self.output, 72)
        for output, size in [(first, (72, 144)), (second, (216, 144))]:
            self.assertEqual(output.parent, self.output)
            with Image.open(output) as image:
                self.assertEqual((image.format, image.size), ('PNG', size))

    def test_multipage_tiff_raw_orientation(self):
        path = self.root / 'scan.TIFF'
        first = Image.new('L', (4, 2), 30)
        second = Image.new('L', (3, 2), 90)
        second.putpixel((0, 0), 200)
        first.save(path, save_all=True, append_images=[second], tiffinfo={274: 6})
        with patch('PIL.TiffImagePlugin.TiffImageFile.load', side_effect=AssertionError):
            pages = list(discover([path]))
        self.assertEqual([(p.page_number, p.error) for p in pages], [(1, None), (2, None)])
        for page, expected in zip(pages, [first, second], strict=True):
            with Image.open(page.materialize(self.output, 300)) as image:
                self.assertEqual(image.size, expected.size)
                self.assertEqual(image.tobytes(), expected.tobytes())
                self.assertNotIn(274, image.getexif())

    def test_jpeg_exif_returns_original(self):
        path = self.root / 'scan.jpg'
        exif = Image.Exif()
        exif[274] = 6
        Image.new('RGB', (4, 2)).save(path, exif=exif)
        page, = discover([path])
        self.assertEqual(page.materialize(self.output, 300), path)
        with Image.open(path) as image:
            self.assertEqual(image.size, (4, 2))

    def test_bad_inputs_do_not_stop_discovery(self):
        for name in ('a.pdf', 'b.png'):
            (self.root / name).write_bytes(b'bad')
        valid = self.root / 'c.png'
        Image.new('L', (2, 2)).save(valid)
        pages = list(discover([self.root / 'missing', self.root]))
        self.assertEqual([p.source.name for p in pages], ['missing', 'a.pdf', 'b.png', 'c.png'])
        for page in pages[:-1]:
            self.assertTrue(page.error)
            self.assertEqual(page.page_number, 1)
            with self.assertRaises(ValueError):
                page.materialize(self.output, 72)
        self.assertIsNone(pages[-1].error)
