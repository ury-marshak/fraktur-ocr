"""Assemble a provisional searchable or diagnostic PDF from JPEGs and batch ALTO."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from PIL import Image
from reportlab import rl_config
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def read_alto(path):
    root = ET.parse(path).getroot()
    if root.findtext('.//{*}MeasurementUnit') != 'pixel':
        raise ValueError(f'Expected pixel coordinates: {path}')
    page, = root.findall('./{*}Layout/{*}Page')
    size = int(page.get('WIDTH')), int(page.get('HEIGHT'))
    lines = []
    for line in page.iterfind('.//{*}TextLine'):
        # This project's ALTO profile stores one raw reading per line.
        string, = line.findall('{*}String')
        text = string.attrib['CONTENT']
        x, y, w, h = (int(line.attrib[k]) for k in ('HPOS', 'VPOS', 'WIDTH', 'HEIGHT'))
        if not (0 <= x < x+w <= size[0] and 0 <= y < y+h <= size[1]):
            raise ValueError(f'Invalid box in {path}')
        if text.strip():
            lines.append((x, y, w, h, text))
    return size, lines


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pages(batch, images):
    latest = {}
    with (batch / 'manifest.jsonl').open(encoding='utf-8') as f:
        for line in f:
            event = json.loads(line)
            latest[event['source'], event['page_number']] = event
    for image in images:
        event = latest[str(image.resolve()), 1]
        if event['status'] not in ('done', 'skipped') or checksum(image) != event['source_sha256']:
            raise ValueError(f'Missing or stale OCR: {image}')
        folder = batch / event['directory']
        xml = folder / 'alto.xml'
        receipt = json.loads((folder / 'complete.json').read_text())
        if checksum(xml) != receipt['outputs']['alto.xml']:
            raise ValueError(f'Changed ALTO: {xml}')
        size, lines = read_alto(xml)
        with Image.open(image) as im:
            if im.format != 'JPEG' or im.size != size or im.mode not in ('L', 'RGB'):
                raise ValueError(f'Expected matching grayscale/RGB JPEG: {image}')
        yield image, size, lines


def transcription(text, literal):
    if literal:
        return text
    return text.replace('ſ', 's').replace('⸗', '-')


def build(batch, images, output, font, dpi=300, diagnostic=False, literal=False):
    if not images or dpi <= 0 or output.suffix.lower() != '.pdf':
        raise ValueError('Expected JPEG scans, a positive DPI and a PDF output path')
    rl_config.useA85 = False  # Keep the JPEG stream binary rather than ASCII-armoring it.
    scale = 72 / dpi
    face = TTFont('ScanText', str(font))
    pdfmetrics.registerFont(face)
    ascent, descent = pdfmetrics.getAscentDescent(face.fontName, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    missing = set()
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / 'issue.pdf'
        pdf = Canvas(str(path), pageCompression=1, pdfVersion=(1, 4), lang='de')
        pdf.setTitle(output.stem)
        for index, (source, (width, height), lines) in enumerate(pages(batch, images), 1):
            pdf.setPageSize((width * scale, height * scale))
            pdf.drawImage(str(source), 0, 0, width * scale, height * scale)
            pdf.bookmarkPage(f'p{index}')
            pdf.addOutlineEntry(source.stem, f'p{index}')
            if diagnostic:
                pdf.setFillColorRGB(.92, .01, .16, alpha=.68)
            for x, y, w, h, raw in lines:
                text = transcription(raw, literal)
                missing.update(c for c in text if ord(c) not in face.face.charToGlyph)
                size = h * scale / (ascent - descent)
                natural = face.stringWidth(text, size)
                if natural <= 0:
                    raise ValueError(f'Zero-width text in {source}: {text!r}')
                obj = pdf.beginText()
                obj.setTextOrigin(x * scale, (height - y) * scale - ascent * size)
                obj.setFont(face.fontName, size)
                obj.setHorizScale(100 * w * scale / natural)
                obj.setTextRenderMode(0 if diagnostic else 3)
                obj.textOut(text)
                # Give copy/paste clients the entire reading, even on tightly fitted lines.
                actual = ('\ufeff' + text).encode('utf-16-be').hex()
                pdf.addLiteral(f'/Span << /ActualText <{actual}> >> BDC')
                pdf.drawText(obj)
                pdf.addLiteral('EMC')
            pdf.showPage()
            print(f'{index:02d} {source.name} {width}x{height} {len(lines)} nonempty lines')
        pdf.save()
        path.replace(output)
    if missing:
        print('Check font coverage for:', sorted(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path, help='JPEG files in desired page order')
    parser.add_argument('--batch', type=Path, required=True, help='Batch output containing manifest.jsonl')
    parser.add_argument('-o', '--output', required=True, type=Path)
    parser.add_argument('--font', type=Path, default=Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf'))
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--diagnostic', action='store_true', help='Show translucent red text instead of invisible text')
    parser.add_argument('--literal', action='store_true', help='Keep long s and the double oblique hyphen as in ALTO')
    args = parser.parse_args()
    build(args.batch, args.images, args.output, args.font, args.dpi, args.diagnostic, args.literal)


if __name__ == '__main__':
    main()
