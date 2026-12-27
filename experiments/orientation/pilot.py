"""N2: controlled whole-page quarter turns, with a native-coordinate sidecar."""
import json
from pathlib import Path

from PIL import Image

SOURCES = {'39': '1919-01_page18.jpg', '9': 'bazar-1888-398.jpg'}
OUT = Path('tmp/orientation')
TURNS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)


def native_box(box, size, turn):
    """Invert CCW quarter turns on exclusive pixel edges, not pixel centers."""
    x, y, r, b = box
    w, h = size
    return ((x, y, r, b), (w-b, x, w-y, r), (w-r, h-b, w-x, h-y), (y, h-r, b, h-x))[turn]


def run(key):
    from fraktur_ocr.pipeline import Engine, write_page
    source = Path('tmp/corpus60/development') / SOURCES[key]
    engine = Engine()
    with Image.open(source) as original:
        for turn, op in enumerate(TURNS):
            folder = OUT / key / str(turn * 90)
            folder.mkdir(parents=True, exist_ok=True)
            image = original.transpose(op) if turn else original
            path = folder / 'input.png'
            image.save(path, compress_level=1)
            page, crops = engine.recognize(path, 'simple', 'eynollah')
            write_page(folder, page, crops)
            del crops
            rows = []
            for line in page['lines']:
                box = native_box(line['box'], original.size, turn)
                patch = original.crop(box)
                if turn:
                    patch = patch.transpose(op)
                if patch.tobytes() != image.crop(line['box']).tobytes():
                    raise ValueError(f'Failed inversion: {turn}, {line["id"]}')
                rows.append(dict(id=line['id'], box=box, raw=line['raw'], conflict=line['conflict']))
            sidecar = dict(source=str(source), size=original.size, coordinates=page['coordinates'],
                           degrees_ccw=turn*90, lines=rows)
            (folder / 'native.json').write_text(json.dumps(sidecar, ensure_ascii=False, indent=2))
            print(turn*90, len(rows), len(page['conflict_ids']), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('row', choices=SOURCES)
    run(parser.parse_args().row)
