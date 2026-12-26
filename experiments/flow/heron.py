"""Invoke the sibling project's local detector only, never its remote routing."""
import json
from pathlib import Path
import sys
from PIL import Image

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root/'src'))
import pulp_layout

labels = json.loads((root/'.venv/share/docling-heron/reference/config.json').read_text())['id2label']
records = []
for path in sorted(Path('tmp/phase-m').glob('page*/scan.jpg')):
    with Image.open(path) as image:
        boxes = pulp_layout.detect(image)['detections']
    records.append(dict(file=str(path), regions=[dict(label=labels[str(k)], score=s, bbox=b) for k,s,b in boxes]))
print(json.dumps(dict(images=records)))
