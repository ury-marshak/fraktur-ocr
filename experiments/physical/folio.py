"""Independent Folio at native aspect; run in its separate CPU environment."""
import csv, hashlib, json
from pathlib import Path
from PIL import Image, ImageOps
from detect_lines import LineDetector

root=Path('tmp/corpus60')
out=Path('tmp/physical/folio')
out.mkdir(exist_ok=True,parents=True)
detector=LineDetector(threads=2)
for idx,row in enumerate(csv.DictReader((root/'manifest.tsv').open(),delimiter='\t'),1):
    path=root/row['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    dest=out/f'{idx}.json'
    if dest.exists(): continue
    with Image.open(path) as im:
        gray=ImageOps.autocontrast(im.convert('L'),cutoff=(.2,1))
        boxes=detector(gray)
    dest.write_text(json.dumps(dict(sha=row['sha256'],boxes=boxes)))
    print(idx,len(boxes),flush=True)
