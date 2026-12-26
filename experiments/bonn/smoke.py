"""Exercise both public entry points on a small synthetic page, with fresh outputs."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import jsonschema
from PIL import Image


def run():
    root = Path(mkdtemp(dir='tmp/bonn', prefix='smoke-'))
    rows = json.loads(Path('tmp/flow/cg/2024-09-24/scores.json').read_text())
    conflicts = [r for r in rows if r['gp'] != r['ey']]
    canvas = Image.new('L', (1300, 1450), 255)
    for i, row in enumerate(conflicts[:6]):
        with Image.open(Path('tmp/binphase/raw') / (row['id']+'.png')) as im:
            canvas.paste(im, (50, 250+60*i))
    image = root / 'smoke.png'
    canvas.save(image)
    common = [image, '--ctc-threads', '2']
    batch = [sys.executable, '-m', 'fraktur_ocr.batch', *common, '-o', root / 'batch',
             '--bonn', 'tmp/bonn/models']
    subprocess.run(batch, check=True)
    enabled = next((root / 'batch').rglob('lines.json'))
    mtime = enabled.stat().st_mtime_ns
    subprocess.run(batch, check=True)
    assert mtime == enabled.stat().st_mtime_ns
    subprocess.run([sys.executable, 'dual_ocr.py', *common, '-o', root / 'default'], check=True)
    default = root / 'default/smoke/lines.json'
    a, b = json.loads(enabled.read_text()), json.loads(default.read_text())
    schema = json.loads(Path('schemas/page-v1.schema.json').read_text())
    for page in a, b:
        jsonschema.validate(page, schema)
    assert 'bonn' not in b and 'bonn' not in b['seconds']
    assert 'bonn' in a and 0 < len(a['conflict_ids']) < len(a['lines'])
    assert [{k: v for k, v in r.items() if k != 'bonn'} for r in a['lines']] == b['lines']
    assert enabled.with_name('alto.xml').read_bytes() == default.with_name('alto.xml').read_bytes()
    print(root, len(a['lines']), 'lines;', len(a['conflict_ids']), 'reviewed')


if __name__ == '__main__':
    run()
