"""Native LIAS graph stage on frozen L3 units. Never load pickles."""
from pathlib import Path
import json
import subprocess
import sys
import xml.etree.ElementTree as ET

import cv2

OUT = Path('tmp/lias')
UP = OUT / 'upstream'
REV = 'f84d5b4fb1d871efe92567c65dfb5d3f3c38e7f3'
cv2.setNumThreads(2)


def read(root):
    data = json.loads((root / 'reading.json').read_text())
    units = {}
    for row in sorted(data['rows'].values(), key=lambda r: r['id']):
        units.setdefault(row['unit'], []).append(row)
    return data, list(units.values())


def bounds(unit):
    x, y, u, v = zip(*(r['box'] for r in unit))
    return min(x), min(y), max(u), max(v)


def run(root):
    from algorithm_based import split_link_by_name
    data, units = read(root)
    dst = OUT / root.name
    dst.mkdir(exist_ok=True)
    scan = dst / 'scan.jpg'
    if not scan.exists():
        scan.symlink_to((root / 'scan.jpg').resolve())
    assert scan.samefile(root / 'scan.jpg')
    xml = ET.Element('Page')
    for i, unit in enumerate(units):
        x, y, u, v = bounds(unit)
        region = ET.SubElement(xml, 'TextRegion')
        ET.SubElement(region, 'Coords', points=f'{x},{y} {u},{y} {u},{v} {x},{v}')
        ET.SubElement(region, 'TextLine', custom=f'structure id:a{i};')
        ET.SubElement(ET.SubElement(region, 'TextEquiv'), 'Unicode').text = ' '.join(r['text'] for r in unit) or '?'
    ET.ElementTree(xml).write(scan.with_suffix('.xml'), encoding='utf-8')
    # Observe directed construction order before the undirected Graph discards it.
    result = {}
    def capture(frame, event, arg):
        if frame.f_code is split_link_by_name.__code__ and event == 'return':
            f = frame.f_locals
            result.update(links=f['links'], horizontal=f['final_shuiping_all'], vertical=f['final_chuizhi_all'],
                          signs={a['index']:a['sign'] for a in f['annotation_list']})
    sys.setprofile(capture)
    try:
        split_link_by_name(str(scan), str(dst) + '/')
    finally:
        sys.setprofile(None)
    (dst / 'graph.json').write_text(json.dumps(result, indent=2))
    print(root.name, len(units), len(result['signs']), len(result['links']), flush=True)


if __name__ == '__main__':
    assert subprocess.check_output(['git', '-C', UP, 'rev-parse', 'HEAD'], text=True).strip() == REV
    sys.path.insert(0, str(UP / 'seperator_detection'))
    for root in sorted(Path('tmp/phase-m').glob('page??')):
        if not sys.argv[1:] or root.name[-2:] in sys.argv[1:]:
            run(root)
