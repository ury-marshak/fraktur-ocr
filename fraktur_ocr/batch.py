"""Resumable collection OCR. Run from the project root with python3 -m fraktur_ocr.batch."""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from PIL import Image

from fraktur_ocr import bonn
from fraktur_ocr.sources import discover


WEIGHTS = ('models/eynollah-main.safetensors', 'models/eynollah-textline.safetensors',
           'models/eynollah-general.safetensors', 'models/german_print_best.mlmodel',
           'models/german_print_fp16.safetensors', 'tmp/port/eynollah_ctc.so')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def configuration(args):
    package = Path(__file__).parent
    code = {str(p.relative_to(package)): digest(p) for p in package.rglob('*.py')}
    models = {f: digest(Path(f)) for f in WEIGHTS}
    if args.bonn is not None:
        models.update({str(path): digest(path) for path in bonn.paths(args.bonn).values()})
    return dict(version=1, code_sha256=signature(code), models=models,
                libraries={k: version(k) for k in ('mlx', 'Pillow', 'pypdfium2', 'opencv-python', 'kraken')},
                segmentation=args.segmentation, pdf_dpi=args.dpi, text_source=args.text_source,
                review=not args.no_review, threads=args.ctc_threads)


def route(width, height, mode, pdf_dpi=None):
    if mode != 'auto':
        return mode
    # A collection-specific heuristic, not a learned distinction between artwork and patterns.
    scaled_width = width * 300 / pdf_dpi if pdf_dpi else width
    return 'quarters' if width > height and scaled_width >= 8000 else 'simple'


def location(source, number):
    # Absolute source identity keeps the same key on a retry with fewer input roots.
    stem = re.sub(r'[^\w.-]+', '-', source.stem)[:48] or 'scan'
    return Path('pages') / f'{stem}-{signature(str(source))[:16]}' / f'{number:06d}'


def atomic_json(path, data):
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def completed(folder, key, names):
    try:
        record = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        if (record['key'] == key and set(record['outputs']) == set(names) and
                all(digest(folder / name) == record['outputs'][name] for name in names)):
            return record['summary']
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def run(args, config, make_engine, export):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    config_id = signature(config)
    configs = out / 'configs'
    configs.mkdir(exist_ok=True)
    atomic_json(configs / f'{config_id}.json', config)
    names = ['lines.json', 'alto.xml'] + (['review.html'] if config['review'] else [])
    engine = None
    previous = None
    counts = dict(done=0, skipped=0, failed=0)
    with (out / 'manifest.jsonl').open('a+', encoding='utf-8') as log:
        # Isolate a partial last event after an abrupt shutdown. Receipts govern resume.
        if log.tell():
            with (out / 'manifest.jsonl').open('rb') as stream:
                stream.seek(-1, 2)
                if stream.read(1) != b'\n':
                    log.write('\n')
        for item in discover(args.inputs, exclude=out):
            source, number = item.source, item.page_number
            relative = location(source, number)
            folder = out / relative
            start = perf_counter()
            event = dict(run_id=run_id, config_id=config_id, source=str(source), page_number=number,
                         directory=str(relative), started=datetime.now(timezone.utc).isoformat())
            try:
                if item.error:
                    raise ValueError(item.error)
                if source != previous:
                    checksum = digest(source)
                    previous = source
                event['source_sha256'] = checksum
                key = signature([config_id, str(source), checksum, number])
                summary = None if args.force else completed(folder, key, names)
                if summary is not None:
                    event.update(status='skipped', **summary)
                else:
                    folder.mkdir(exist_ok=True, parents=True)
                    with TemporaryDirectory(dir=folder) as tmp:
                        stage = Path(tmp)
                        image = item.materialize(stage, args.dpi)
                        with Image.open(image) as im:
                            width, height = im.size
                        dpi = args.dpi if source.suffix.lower() == '.pdf' else None
                        mode = route(width, height, args.segmentation, dpi)
                        if engine is None:
                            engine = make_engine(threads=args.ctc_threads)
                        page, lines = engine.recognize(image, mode, args.text_source, source=source, page_number=number)
                        page.update(source_sha256=checksum, config_id=config_id, pdf_render_dpi=dpi)
                        export(stage, page, lines, review=config['review'])
                        summary = dict(segmentation=mode, lines=len(lines), conflicts=len(page['conflict_ids']),
                                       width=width, height=height)
                        hashes = {name: digest(stage / name) for name in names}
                        (folder / 'complete.json').unlink(missing_ok=True)
                        for name in names:
                            (stage / name).replace(folder / name)
                        if not config['review']:
                            (folder / 'review.html').unlink(missing_ok=True)
                        atomic_json(folder / 'complete.json', dict(key=key, outputs=hashes, summary=summary))
                        event.update(status='done', **summary)
                        del lines, page
            except Exception as exc:
                event.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            counts[event['status']] += 1
            event['elapsed'] = round(perf_counter() - start, 3)
            log.write(json.dumps(event, ensure_ascii=False) + '\n')
            log.flush()
            print(f"{event['status']} {source} #{number} → {relative} {event.get('error', '')}", flush=True)
    print(' · '.join(f'{k}: {n}' for k, n in counts.items()))
    if not sum(counts.values()):
        print('No supported sources found.', file=sys.stderr)
        return 2
    return int(bool(counts['failed']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=300, help='PDF raster DPI (default 300)')
    parser.add_argument('--segmentation', choices=['auto', 'simple', 'quarters', 'baseline'], default='auto')
    parser.add_argument('--text-source', choices=['eynollah', 'german_print'], default='eynollah')
    parser.add_argument('--ctc-threads', type=int, default=8)
    parser.add_argument('--no-review', action='store_true', help='omit embedded-crop HTML to reduce disk space')
    parser.add_argument('--force', action='store_true', help='ignore successful page receipts')
    bonn.option(parser)
    args = parser.parse_args(argv)
    if not 1 <= args.ctc_threads <= 64 or not 1 <= args.dpi <= 1200:
        parser.error('Use 1–64 CTC threads and 1–1200 DPI')
    if any(p.resolve().is_relative_to(args.output.resolve()) for p in args.inputs):
        parser.error('Inputs cannot be inside the output directory')

    def engine(**kwargs):
        from fraktur_ocr.pipeline import Engine
        return Engine(bonn_dir=args.bonn, **kwargs)

    def export(*args, **kwargs):
        from fraktur_ocr.pipeline import write_page
        write_page(*args, **kwargs)

    return run(args, configuration(args), engine, export)


if __name__ == '__main__':
    sys.exit(main())
