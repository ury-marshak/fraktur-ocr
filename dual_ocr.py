"""Run automatic B3 layout once, then compare German Print MLX and Eynollah."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from b3_regions import regions
from benchmark_layout import components, crop
from benchmark_lines import BBoxLine, RecognitionTaskModel, config, mx, net, recognize
from enhance import enhance
from eynollah_lines import line_mask
from layout_regions import infer, ort
from ocr_review import compare, report


def segment(source, layout):
    with Image.open(source) as image:
        original = np.asarray(image.convert('L'))
    with TemporaryDirectory(dir='tmp') as work:
        gray = cv2.imread(str(enhance(source, Path(work))), 0)
    if gray is None or gray.shape != original.shape:
        raise ValueError(f'Enhancement failed or changed dimensions: {source}')
    if gray.shape[0] * 1200 < gray.shape[1] * layout.get_inputs()[0].shape[1]:
        raise ValueError('Expected a full page, not a wide strip')
    mask = line_mask(Image.fromarray(gray))
    labels = regions(infer(layout, gray, 'main'), mask)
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


def eynollah(lines, cnn, fn):
    tiles, counts = [], []
    for _, _, enhanced, raw in lines:
        cut = cnn.split_point(np.asarray(enhanced)[:, :, None], 32)
        pieces = np.hsplit(raw, [cut]) if cut else [raw]
        counts.append(len(pieces))
        for piece in pieces:
            pad = int(piece.shape[0] * .05)
            rgb = cv2.cvtColor(np.pad(piece, pad, constant_values=255), cv2.COLOR_GRAY2RGB)
            tiles.append(cnn.normalize(rgb, 32, 512))

    def decode(batch):
        rgb = np.stack(batch)
        chars, _ = cnn.predict(fn, rgb, rgb)
        return [b''.join(c for c in row.tolist() if c != b'[UNK]').decode() for row in chars]

    with ThreadPoolExecutor(8) as pool:
        batches = pool.map(decode, (tiles[i:i + 8] for i in range(0, len(tiles), 8)))
        texts = [text for batch in batches for text in batch]
    if len(texts) != len(tiles):
        raise RuntimeError('Eynollah output count mismatch')
    pos = 0
    for count in counts:
        yield ' '.join(texts[pos:pos + count])
        pos += count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pages', nargs='+', type=Path)
    parser.add_argument('-o', '--output', type=Path, default=Path('tmp/dual'))
    args = parser.parse_args()
    if len({p.stem.casefold() for p in args.pages}) != len(args.pages):
        parser.error('Page stems must be unique within an output directory')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '12')
    import expc_cnn as cnn

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 5
    layout = ort.InferenceSession('models/eynollah-main.onnx', opts, providers=['CPUExecutionProvider'])
    mx.enable_compile()
    net._step = mx.compile(net._step)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    gp = model, config(model, 'cpu', 96), net.GermanPrint.load('models/german_print_fp16.safetensors')
    saved = cnn.tf.saved_model.load('models/models_eynollah/model_eynollah_ocr_cnnrnn_20250930')
    fn = saved.signatures['serving_default']
    for source in args.pages:
        lines = list(segment(source, layout))
        readings = zip(lines, german_print(lines, *gp), eynollah(lines, cnn, fn), strict=True)
        rows = [dict(id=i, region=region, box=box, **compare(a, b))
                for i, ((region, box, _, _), a, b) in enumerate(readings)]
        conflicts = [r for r in rows if r['conflict']]
        folder = args.output / source.stem
        folder.mkdir(parents=True, exist_ok=True)
        data = dict(source=str(source.resolve()), lines=rows, conflict_ids=[r['id'] for r in conflicts])
        (folder / 'lines.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        (folder / 'review.html').write_text(report(source.name, rows, lines))
        print(f'{source}: {len(rows)} lines, {len(conflicts)} conflicts → {folder}', flush=True)


if __name__ == '__main__':
    main()
