"""Optional Chronicling Germany review readings. No model dependencies at CLI parse time."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .review import normalize

SOURCES = {
    '2024-09-24': '54ad3dc2f49b829673ad07d1905f42a69f90831045ea1243263f6144695bd397',
    '2025-05-14': '42a8dae49166824f8ca6c695f6589d23e878c74e6005470b853ccaf8ab43aef9',
}


def option(parser):
    parser.add_argument('--bonn', type=Path, metavar='DIR',
                        help='Add both Bonn MLX FP32 readings on normalized conflicts (export directory)')


def paths(folder):
    return {date: folder / f'bonn_{date}_fp32.safetensors' for date in SOURCES}


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def levels(raw):
    """B0 per-line levels on the original grayscale, not display-enhanced pixels."""
    lo, hi = np.percentile(raw, [1, 85])
    if hi > lo + 20:
        raw = np.clip((raw.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype('B')
    return Image.fromarray(raw)


def annotate(page, lines, readers):
    selected = [(row, raw) for row, (_, _, _, raw) in zip(page['lines'], lines, strict=True)
                if row['conflict']]
    crops = [levels(raw) for _, raw in selected]
    page['bonn'] = dict(selection='normalized-conflict', input='raw-line-levels-1-85-v1',
                        backend='mlx-fp32', decoder='rust', beam_width=10,
                        models={date: info for date, (info, _) in readers.items()})
    if not crops:
        return
    for date, (_, recognize) in readers.items():
        for (row, _), (text, signal) in zip(selected, recognize(crops), strict=True):
            row.setdefault('bonn', {})[date] = dict(raw=text, normalized=normalize(text), ctc=signal)
