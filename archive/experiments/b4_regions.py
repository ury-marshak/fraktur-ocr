"""DocStructBench 1024: run after sourcing kraken-env.sh from the project root."""
import os
from unittest.mock import MagicMock
from pathlib import Path
import sys

OUT = Path('tmp/expB/B4')
sys.path.insert(0, str(OUT / 'deps'))

import cv2
import numpy as np
import torch
import torchvision  # initialize Torch before optional import shims

os.environ.update(YOLO_CONFIG_DIR=str(OUT / 'config'), YOLO_AUTOINSTALL='false', HOME=str(OUT.resolve()))
# Optional plotting, hub and exploration imports are unused in inference.
class OfflineMixin:
    def __init_subclass__(cls, **kwargs):
        pass

sys.modules['huggingface_hub'] = MagicMock(PyTorchModelHubMixin=OfflineMixin)
for module in ('matplotlib', 'matplotlib.pyplot', 'matplotlib.patches', 'matplotlib.colors',
               'matplotlib.ticker', 'matplotlib.font_manager', 'matplotlib.backends.backend_agg',
               'pandas', 'seaborn'):
    sys.modules[module] = MagicMock()


# Recursively split at whitespace, preferring columns within each page band.
def reading_order(boxes):
    for axis in (0, 1):
        ordered = sorted(boxes, key=lambda b: b[axis])
        edge = 0
        for i, box in enumerate(ordered):
            if i and box[axis] >= edge:
                return reading_order(ordered[:i]) + reading_order(ordered[i:])
            edge = max(edge, box[axis + 2])
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def predict(session, names, image):
    h, w = image.shape[:2]
    scale = 1024 / max(h, w)
    rw, rh = round(w * scale), round(h * scale)
    x, y = (1024 - rw) // 2, (1024 - rh) // 2
    canvas = np.full((1024, 1024, 3), 114, np.uint8)
    canvas[y:y+rh, x:x+rw] = cv2.resize(image, (rw, rh))
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
    rows = session(torch.from_numpy(blob))[0].numpy()
    boxes = []
    for left, top, right, bottom, score, cls in rows:
        if score < 0.2 or names[int(cls)] not in {
            'title', 'plain text', 'figure_caption', 'table_caption',
            'table_footnote', 'formula_caption',
        }:
            continue
        l, r = np.clip(np.rint((np.array([left, right]) - x) * w / rw), 0, w).astype(int)
        t, b = np.clip(np.rint((np.array([top, bottom]) - y) * h / rh), 0, h).astype(int)
        if l < r and t < b:
            boxes.append((l, t, r, b, score))
    labels = np.zeros((h, w), np.uint16)
    for idx, (l, t, r, b, _) in sorted(enumerate(reading_order(boxes), 1), key=lambda p: p[1][4]):
        labels[t:b, l:r] = idx  # higher confidence wins overlaps
    labels = cv2.resize(labels, (2000, round(h * 2000 / w)), interpolation=cv2.INTER_NEAREST)
    # Close gaps if a box was completely occluded or lost during resizing.
    present = np.bincount(labels.ravel()) > 0
    present[0] = False
    return np.cumsum(present, dtype=np.uint16)[labels]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    session = torch.load(OUT / 'model.pt', map_location='cpu', weights_only=False)['model'].float().eval()
    head = session.model[-1]
    head.export, head.format, head.max_det = True, 'onnx', 300
    names = session.names
    print(names)
    for path in sorted(Path('tmp/heldout').glob('[0-9][0-9][0-9][0-9]*-levels.png')):
        labels = predict(session, names, cv2.imread(str(path)))
        dest = OUT / (path.name[:4] + '.png')
        if not cv2.imwrite(str(dest), labels):
            raise OSError(dest)
        print(dest, labels.shape, labels.max(), f'{np.count_nonzero(labels)/labels.size:.1%}')


if __name__ == '__main__':
    main()
