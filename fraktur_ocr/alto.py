"""Line-level ALTO 4.4 export in original image pixels."""
import re
from itertools import groupby
from xml.etree import ElementTree as ET


_NS = 'http://www.loc.gov/standards/alto/ns-v4#'
_SCHEMA = 'https://www.loc.gov/standards/alto/v4/alto-4-4.xsd'
_INVALID_XML = re.compile('[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]')


def _clean(value):
    return _INVALID_XML.sub('\ufffd', value)


def _geometry(left, top, right, bottom):
    return dict(HPOS=str(left), VPOS=str(top), WIDTH=str(right - left), HEIGHT=str(bottom - top))


def render(page: dict) -> str:
    """Serialize one page, using the caller's selected text without tokenizing it."""
    root = ET.Element('alto', xmlns=_NS, SCHEMAVERSION='4.4')
    root.set('{http://www.w3.org/2001/XMLSchema-instance}schemaLocation', f'{_NS} {_SCHEMA}')
    description = ET.SubElement(root, 'Description')
    ET.SubElement(description, 'MeasurementUnit').text = 'pixel'
    source = ET.SubElement(description, 'sourceImageInformation')
    ET.SubElement(source, 'fileName').text = _clean(page['source'])
    processing = ET.SubElement(description, 'Processing', ID='ocr')
    ET.SubElement(processing, 'processingCategory').text = 'contentGeneration'
    ET.SubElement(processing, 'processingStepDescription').text = _clean(page['text_source'])

    number = page['page_number']
    width, height = page['width'], page['height']
    layout = ET.SubElement(root, 'Layout')
    image = ET.SubElement(layout, 'Page', ID=f'P{number}', PHYSICAL_IMG_NR=str(number),
                          WIDTH=str(width), HEIGHT=str(height), PROCESSINGREFS='ocr')
    space = ET.SubElement(image, 'PrintSpace', **_geometry(0, 0, width, height))

    # Recovered lines can interrupt a region. Group only consecutive runs so
    # document order remains reading order, even when a region resumes later.
    runs = groupby(page['lines'], key=lambda row: row['region'])
    for index, (_, run) in enumerate(runs, 1):
        rows = list(run)
        left, top, right, bottom = zip(*(row['box'] for row in rows))
        bounds = _geometry(min(left), min(top), max(right), max(bottom))
        block = ET.SubElement(space, 'TextBlock', ID=f'B{index}', **bounds)
        for position, row in enumerate(rows, 1):
            line = ET.SubElement(block, 'TextLine', ID=f'L{index}_{position}', **_geometry(*row['box']))
            ET.SubElement(line, 'String', CONTENT=_clean(row['text']))

    ET.indent(root)
    return ET.tostring(root, encoding='unicode', xml_declaration=True)
