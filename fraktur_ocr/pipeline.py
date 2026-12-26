"""Run automatic B3 layout once, then compare German Print MLX and Eynollah."""
import argparse
import json
import os
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from fraktur_ocr import bonn
from fraktur_ocr.layout.regions import regions
from fraktur_ocr.layout.crops import components, crop
import mlx.core as mx
from fraktur_ocr.recognition import german_print as gp_model
from fraktur_ocr.enhance import enhance
from fraktur_ocr.layout.tiles import line_mask, cpu_tile
from fraktur_ocr.layout.masks import infer, region_mask, runtime
from fraktur_ocr.recognition.ctc import combine
from fraktur_ocr.review import compare, report


def load_layout(backend):
    if backend == 'cpu':
        ort = runtime()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 5
        model = ort.InferenceSession('models/eynollah-main.onnx', opts, providers=['CPUExecutionProvider'])
        return cpu_tile, lambda gray: infer(model, gray, 'main')
    if backend in ('mlx-fused', 'mlx-split'):
        from fraktur_ocr.layout.decoder import FusedLayout
        arm = 'E3' if backend == 'mlx-fused' else 'E5'
        main = FusedLayout('main', arm)
        lines = FusedLayout('textline', arm)
    else:
        from fraktur_ocr.layout.network import LayoutNetwork
        dtype = mx.float32 if backend == 'mlx-fp32' else mx.float16
        main = LayoutNetwork('main', dtype)
        lines = LayoutNetwork('textline', dtype)
    return lines, lambda gray: region_mask(gray, 'main', main.size, main)


def segment(source, layout, segmentation='baseline'):
    with Image.open(source) as image:
        original = np.asarray(image.convert('L'))
    with TemporaryDirectory(dir='tmp') as work:
        gray = cv2.imread(str(enhance(source, Path(work))), 0)
    if gray is None or gray.shape != original.shape:
        raise ValueError(f'Enhancement failed or changed dimensions: {source}')
    # The pinned main-region model requires at least one 1088px-high tile.
    if segmentation == 'baseline' and gray.shape[0] * 1200 < gray.shape[1] * 1088:
        raise ValueError('Expected a full page, not a wide strip')
    if segmentation == 'baseline':
        yield from _segment_view(gray, original, layout)
        return
    from fraktur_ocr.layout.recovery import merge, windows
    width = gray.shape[1]
    base = list(_segment_view(gray, original, layout))
    strips = [(x, r, list(_segment_view(gray[:, x:r], original[:, x:r], layout)))
              for x, r in windows(width, segmentation)]
    yield from merge(base, strips, width, gray=gray, prefer_strips=segmentation == 'quarters')


def _segment_view(gray, original, layout):
    predict_tile, predict_regions = layout
    mask = line_mask(Image.fromarray(gray), predict_tile)
    labels = regions(predict_regions(gray), mask)
    cc, stats, groups = components(mask, labels)
    for region, group in groups:
        pair = crop(gray, cc, stats, group, original=original)
        if pair is not None:
            yield region, *pair


def german_print(lines, cfg, engine, decoder):
    for start in range(0, len(lines), 200):
        crops = [im for _, _, im, _ in lines[start:start + 200]]
        yield from gp_model.recognize(crops, cfg, engine, decoder)


def eynollah(lines, predict):
    from fraktur_ocr.recognition.eynollah_input import split_point, normalize
    tiles, counts = [], []
    for _, _, enhanced, raw in lines:
        cut = split_point(np.asarray(enhanced)[:, :, None], 32)
        pieces = np.hsplit(raw, [cut]) if cut else [raw]
        counts.append(len(pieces))
        for piece in pieces:
            pad = int(piece.shape[0] * .05)
            rgb = cv2.cvtColor(np.pad(piece, pad, constant_values=255), cv2.COLOR_GRAY2RGB)
            tiles.append(normalize(rgb, 32, 512))
    texts = list(predict(tiles))
    if len(texts) != len(tiles):
        raise RuntimeError('Eynollah output count mismatch')
    pos = 0
    for count in counts:
        pieces = texts[pos:pos + count]
        if isinstance(pieces[0], str):  # TensorFlow reference emits only text.
            yield ' '.join(pieces), None
        else:
            yield combine(pieces)
        pos += count


def tensorflow_predictor():
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '12')
    import sys
    sys.path.insert(0, 'tmp/expC/cnn/deps')
    import tensorflow as tf
    saved = tf.saved_model.load('models/models_eynollah/model_eynollah_ocr_cnnrnn_20250930')

    def decode(batch):
        rgb = np.stack(batch)
        tensor = tf.constant(rgb)
        result = saved.signatures['serving_default'](image=tensor, image_bin=tensor)
        chars = next(v.numpy() for v in result.values() if v.dtype == tf.string)
        return [b''.join(c for c in row.tolist() if c != b'[UNK]').decode() for row in chars]

    def predict(tiles):
        with ThreadPoolExecutor(8) as pool:
            batches = pool.map(decode, (tiles[i:i + 8] for i in range(0, len(tiles), 8)))
            for batch in batches:
                yield from batch
    return predict


class Engine:
    """Reusable inference state for one run, shared by both CLIs."""
    def __init__(self, layout='mlx-fused', eynollah_backend='mlx-fp32', threads=8, *, bonn_dir=None):
        self.layout_backend = layout
        self.eynollah_backend = eynollah_backend
        self.layout = load_layout(layout)
        self.gp = gp_model.load(threads)
        self.bonn = None
        if bonn_dir is not None:
            from fraktur_ocr.recognition.bonn import load
            self.bonn = load(bonn_dir, threads)
        self.decoder = 'tensorflow' if eynollah_backend == 'tensorflow' else 'rust'
        if self.decoder == 'rust':
            from fraktur_ocr.recognition.mlx_eynollah import Eynollah
            dtype = mx.float32 if eynollah_backend == 'mlx-fp32' else mx.float16
            self.predict = partial(Eynollah(dtype, threads=threads).predict, signals=True)
        else:
            self.predict = tensorflow_predictor()

    def recognize(self, image, segmentation, text_source, *, source=None, page_number=1):
        start = perf_counter()
        with Image.open(image) as im:
            width, height = im.size
        lines = list(segment(image, self.layout, segmentation))
        segmented = perf_counter()
        german = list(german_print(lines, *self.gp))
        first = perf_counter()
        general = list(eynollah(lines, self.predict)) if lines else []
        second = perf_counter()
        rows = []
        for i, ((region, box, _, _), (a, gp), (b, ey)) in enumerate(zip(lines, german, general, strict=True)):
            row = dict(id=i, region=region, box=box, **compare(a, b), ctc=dict(german_print=gp, eynollah=ey))
            row['text'] = row['raw'][text_source]
            rows.append(row)
        page = dict(schema_version=1, source=str((source or image).resolve()), page_number=page_number,
                    width=width, height=height, coordinates='pixels:top-left:xyxy-exclusive',
                    segmentation=segmentation, text_source=text_source, eynollah_backend=self.eynollah_backend,
                    ctc_decoder=self.decoder, german_print_decoder='rust', beam_width=10,
                    layout_backend=self.layout_backend, lines=rows,
                    conflict_ids=[r['id'] for r in rows if r['conflict']],
                    seconds=dict(layout=segmented-start, german_print=first-segmented, eynollah=second-first))
        if self.bonn is not None:
            start = perf_counter()
            bonn.annotate(page, lines, self.bonn)
            page['seconds']['bonn'] = perf_counter() - start
        return page, lines


def write_page(folder, page, lines, review=True):
    from fraktur_ocr.alto import render
    folder.mkdir(parents=True, exist_ok=True)
    xml = render(page)
    if review:
        title = f"{Path(page['source']).name} · page {page['page_number']}"
        (folder / 'review.html').write_text(report(title, page['lines'], lines), encoding='utf-8')
    (folder / 'alto.xml').write_text(xml, encoding='utf-8')
    (folder / 'lines.json').write_text(json.dumps(page, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pages', nargs='+', type=Path)
    parser.add_argument('-o', '--output', type=Path, default=Path('tmp/dual'))
    parser.add_argument('--eynollah', choices=['tensorflow', 'mlx', 'mlx-fp32'], default='mlx-fp32',
                        help='Eynollah backend: MLX FP32 (default), MLX FP16 (mlx), or TensorFlow')
    parser.add_argument('--ctc-threads', type=int, help='Rust worker count (default: 8)')
    parser.add_argument('--layout', choices=['cpu', 'mlx-fp32', 'mlx-fp16', 'mlx-fused', 'mlx-split'], default='mlx-fused',
                        help='Segmentation networks only; default: mlx-fused (E3 FP32)')
    parser.add_argument('--segmentation', choices=['baseline', 'simple', 'quarters'], default='baseline',
                        help='Full page only, add two vertical strips, or prioritize four overlapping pattern strips')
    parser.add_argument('--text-source', choices=['eynollah', 'german_print'], default='eynollah')
    bonn.option(parser)
    args = parser.parse_args()
    if args.ctc_threads is not None and not 1 <= args.ctc_threads <= 64:
        parser.error('--ctc-threads requires Rust and a count between 1 and 64')
    if len({p.stem.casefold() for p in args.pages}) != len(args.pages):
        parser.error('Page stems must be unique within an output directory')

    engine = Engine(args.layout, args.eynollah, args.ctc_threads or 8, bonn_dir=args.bonn)
    for source in args.pages:
        page, lines = engine.recognize(source, args.segmentation, args.text_source)
        folder = args.output / source.stem
        start = perf_counter()
        write_page(folder, page, lines)
        times = page['seconds']
        print(f"Layout and crops {times['layout']:.3f}s | German Print {times['german_print']:.3f}s | "
              f"Eynollah ({args.eynollah}) {times['eynollah']:.3f}s | export {perf_counter()-start:.3f}s")
        print(f"{source}: {len(lines)} lines, {len(page['conflict_ids'])} conflicts → {folder}", flush=True)


if __name__ == '__main__':
    main()
