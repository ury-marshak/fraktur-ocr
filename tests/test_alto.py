import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from fraktur_ocr.alto import render


NS = 'http://www.loc.gov/standards/alto/ns-v4#'
SCHEMA = Path('tmp/alto-4-4.xsd')
XLINK = Path('tmp/alto-xlink.xsd')


class AltoTest(unittest.TestCase):
    def setUp(self):
        self.page = dict(width=800, height=1200, source='Scans/A & B/<1>.png',
                         page_number=7, text_source='eynollah', lines=[
            dict(id=8, region=5, box=[100, 80, 300, 110], text='  ſ & "<a>"\t  🖋',
                 raw=dict(eynollah='not selected')),
            dict(id=3, region=5, box=[80, 20, 200, 50], text=''),
            dict(id=4, region=1, box=[500, 20, 800, 50], text='third'),
            dict(id=9, region=5, box=[0, 1150, 200, 1200], text='last'),
        ])

    def test_metadata(self):
        root = ET.fromstring(render(self.page))
        self.assertEqual(root.tag, f'{{{NS}}}alto')
        self.assertEqual(root.get('SCHEMAVERSION'), '4.4')
        description = root.find(f'{{{NS}}}Description')
        self.assertEqual(description.findtext('{*}MeasurementUnit'), 'pixel')
        self.assertEqual(description.findtext('{*}sourceImageInformation/{*}fileName'), self.page['source'])
        processing = description.find('{*}Processing')
        self.assertEqual(processing.findtext('{*}processingStepDescription'), 'eynollah')
        page = root.find('{*}Layout/{*}Page')
        self.assertEqual(page.get('PROCESSINGREFS'), processing.get('ID'))
        self.assertEqual(page.get('PHYSICAL_IMG_NR'), '7')
        self.assertEqual((page.get('WIDTH'), page.get('HEIGHT')), ('800', '1200'))

    def test_region_runs_and_line_geometry(self):
        root = ET.fromstring(render(self.page))
        blocks = root.findall('.//{*}PrintSpace/{*}TextBlock')
        self.assertEqual([len(block) for block in blocks], [2, 1, 1])
        keys = ('HPOS', 'VPOS', 'WIDTH', 'HEIGHT')
        self.assertEqual([blocks[0].get(k) for k in keys], ['80', '20', '220', '90'])
        lines = root.findall('.//{*}TextLine')
        for line, row in zip(lines, self.page['lines'], strict=True):
            x, y, r, b = row['box']
            self.assertEqual([int(line.get(k)) for k in keys], [x, y, r - x, b - y])
            self.assertEqual(len(line), 1)
            self.assertEqual(line.find('{*}String').attrib, {'CONTENT': row['text']})
        ids = [el.get('ID') for el in root.iter() if 'ID' in el.attrib]
        self.assertEqual(len(ids), len(set(ids)))

    def test_invalid_xml_characters(self):
        self.page['source'] = 'a\x00b'
        self.page['lines'][0]['text'] = '\ud800\x0b\uffff\n\r'
        root = ET.fromstring(render(self.page))
        self.assertEqual(root.findtext('.//{*}fileName'), 'a�b')
        self.assertEqual(root.find('.//{*}String').get('CONTENT'), '���\n\r')

    def test_empty_page(self):
        root = ET.fromstring(render(dict(self.page, lines=[], text_source='german_print')))
        self.assertEqual(root.findtext('.//{*}processingStepDescription'), 'german_print')
        self.assertIsNotNone(root.find('.//{*}PrintSpace'))
        self.assertIsNone(root.find('.//{*}TextBlock'))

    @unittest.skipUnless(SCHEMA.exists() and XLINK.exists(), 'local LOC ALTO and XLink schemas required')
    def test_loc_schema(self):
        from lxml import etree

        schema = etree.parse(str(SCHEMA))
        # Resolve LOC's HTTP import locally, without changing either schema file.
        schema.find('{http://www.w3.org/2001/XMLSchema}import').set('schemaLocation', XLINK.name)
        validator = etree.XMLSchema(schema)
        for page in (self.page, dict(self.page, lines=[])):
            validator.assertValid(etree.fromstring(render(page).encode('utf-8')))
