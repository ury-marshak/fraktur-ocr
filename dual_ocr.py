"""Run automatic B3 layout once, then compare German Print MLX and Eynollah."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from b3_regions import regions
from benchmark_layout import components, crop
from benchmark_lines import BBoxLine, RecognitionTaskModel, config, mx, net, recognize
from enhance import enhance
from eynollah_lines import line_mask, cpu_tile
from layout_regions import infer, region_mask, runtime
from ocr_review import compare, report


def load_layout(backend):
    if backend == 'cpu':
        ort = runtime()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 5
        model = ort.InferenceSession('models/eynollah-main.onnx', opts, providers=['CPUExecutionProvider'])
        return cpu_tile, lambda gray: infer(model, gray, 'main')
    if backend in ('mlx-fused', 'mlx-split'):
        from layout_decoder import ExperimentalLayout
        arm = 'E3' if backend == 'mlx-fused' else 'E5'
        main = ExperimentalLayout('main', arm)
        lines = ExperimentalLayout('textline', arm)
    else:
        from mlx_layout import LayoutNetwork
        dtype = mx.float32 if backend == 'mlx-fp32' else mx.float16
        main = LayoutNetwork('main', dtype)
        lines = LayoutNetwork('textline', dtype)
    return lines, lambda gray: region_mask(gray, 'main', main.size, main)


def segment(source, layout):
    with Image.open(source) as image:
        original = np.asarray(image.convert('L'))
    with TemporaryDirectory(dir='tmp') as work:
        gray = cv2.imread(str(enhance(source, Path(work))), 0)
    if gray is None or gray.shape != original.shape:
        raise ValueError(f'Enhancement failed or changed dimensions: {source}')
    # The pinned main-region model requires at least one 1088px-high tile.
    if gray.shape[0] * 1200 < gray.shape[1] * 1088:
        raise ValueError('Expected a full page, not a wide strip')
    predict_tile, predict_regions = layout
    mask = line_mask(Image.fromarray(gray), predict_tile)
    labels = regions(predict_regions(gray), mask)
    cc, stats, groups = components(mask, labels)
    for region, group in groups:
        pair = crop(gray, cc, stats, group, original=original)
        if pair is not None:
            yield region, *pair


def german_print(lines, model, cfg, engine):
    for start in range(0, len(lines), 200):
        items = [(BBoxLine(id=str(i), bbox=box), im)
                 for i, (_, box, im, _) in enumerate(lines[start:start + 200], start)]
        yield from recognize(items, model, cfg, engine)


def eynollah(lines, predict):
    from eynollah_input import split_point, normalize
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
        yield ' '.join(texts[pos:pos + count])
        pos += count


def tensorflow_predictor():
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '12')
    import expc_cnn as cnn
    saved = cnn.tf.saved_model.load('models/models_eynollah/model_eynollah_ocr_cnnrnn_20250930')

    def decode(batch):
        rgb = np.stack(batch)
        chars, _ = cnn.predict(saved.signatures['serving_default'], rgb, rgb)
        return [b''.join(c for c in row.tolist() if c != b'[UNK]').decode() for row in chars]

    def predict(tiles):
        with ThreadPoolExecutor(8) as pool:
            batches = pool.map(decode, (tiles[i:i + 8] for i in range(0, len(tiles), 8)))
            for batch in batches:
                yield from batch
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pages', nargs='+', type=Path)
    parser.add_argument('-o', '--output', type=Path, default=Path('tmp/dual'))
    parser.add_argument('--eynollah', choices=['tensorflow', 'mlx', 'mlx-fp32'], default='mlx-fp32',
                        help='Eynollah backend: MLX FP32 (default), MLX FP16 (mlx), or TensorFlow')
    parser.add_argument('--ctc-threads', type=int, help='Rust worker count (default: 8)')
    parser.add_argument('--layout', choices=['cpu', 'mlx-fp32', 'mlx-fp16', 'mlx-fused', 'mlx-split'], default='mlx-fused',
                        help='Segmentation networks only; default: mlx-fused (E3 FP32)')
    args = parser.parse_args()
    if args.eynollah == 'tensorflow' and args.ctc_threads is not None:
        parser.error('CTC options require --eynollah mlx or mlx-fp32')
    if args.ctc_threads is not None and not 1 <= args.ctc_threads <= 64:
        parser.error('--ctc-threads requires Rust and a count between 1 and 64')
    if len({p.stem.casefold() for p in args.pages}) != len(args.pages):
        parser.error('Page stems must be unique within an output directory')

    layout = load_layout(args.layout)
    mx.enable_compile()
    net._step = mx.compile(net._step)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    gp = model, config(model, 'cpu', 96), net.GermanPrint.load('models/german_print_fp16.safetensors')
    if args.eynollah in ('mlx', 'mlx-fp32'):
        from mlx_eynollah import Eynollah
        decoder = 'rust'
        dtype = mx.float32 if args.eynollah == 'mlx-fp32' else mx.float16
        predict = Eynollah(dtype, threads=args.ctc_threads or 8).predict
    else:
        decoder = 'tensorflow'
        predict = tensorflow_predictor()
    for source in args.pages:
        start = perf_counter()
        lines = list(segment(source, layout))
        segmented = perf_counter()
        german = list(german_print(lines, *gp))
        first = perf_counter()
        general = list(eynollah(lines, predict))
        second = perf_counter()
        readings = zip(lines, german, general, strict=True)
        rows = [dict(id=i, region=region, box=box, **compare(a, b))
                for i, ((region, box, _, _), a, b) in enumerate(readings)]
        conflicts = [r for r in rows if r['conflict']]
        folder = args.output / source.stem
        folder.mkdir(parents=True, exist_ok=True)
        data = dict(source=str(source.resolve()), eynollah_backend=args.eynollah,
                    ctc_decoder=decoder, layout_backend=args.layout,
                    lines=rows, conflict_ids=[r['id'] for r in conflicts])
        (folder / 'lines.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        (folder / 'review.html').write_text(report(source.name, rows, lines))
        print(f'Layout and crops {segmented-start:.3f}s | German Print {first-segmented:.3f}s | '
              f'Eynollah ({args.eynollah}) {second-first:.3f}s | review {perf_counter()-second:.3f}s')
        print(f'{source}: {len(rows)} lines, {len(conflicts)} conflicts → {folder}', flush=True)


if __name__ == '__main__':
    main()
