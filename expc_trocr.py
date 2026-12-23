"""C4: Eynollah TrOCR 20250919 on supplied line crops. Run from the repo root."""
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

START = perf_counter()
ROOT = Path('tmp/expC')
WORK = ROOT / 'trocr'
MODEL = Path('models/models_eynollah/model_eynollah_ocr_trocr_20250919')
sys.path.insert(0, str(WORK / 'deps'))

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import torch
import transformers
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def pieces(path):
    # Eynollah 541c7486: run_trocr and utils_ocr's non-overlapping split.
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    if h <= 0.1 * w:
        profile = gaussian_filter1d(image[:, :, 0].sum(axis=0), 3)
        peaks, _ = find_peaks(profile, height=0)
        if len(peaks) > 70:
            margin = int(0.06 * w)
            peaks = peaks[(peaks > int(w / 2 - margin)) & (peaks < int(w / 2 + margin))]
            cut = peaks[np.argmax(profile[peaks])]
            return [image[:, :cut], image[:, cut:]]
    return [image]


def save(path, data):
    temp = WORK / (path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


@torch.inference_mode()
def main(batch_size=32):
    rows = [(r['id'], r['path']) for r in json.loads((ROOT / 'manifest.json').read_text())]
    assert len(set(key for key, _ in rows)) == len(rows) >= 190
    assert torch.backends.mps.is_available()
    torch.set_num_threads(4)
    load_start = perf_counter()
    proc = TrOCRProcessor.from_pretrained(MODEL, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(
        MODEL, weights_only=True, local_files_only=True
    ).eval().to('mps')
    # Transformers 5 drops these legacy generation settings from config.json.
    saved = json.loads((MODEL / 'config.json').read_text())
    for name in ('num_beams','no_repeat_ngram_size','length_penalty','max_length','early_stopping'):
        setattr(model.generation_config, name, saved[name])
    model.generation_config.use_cache = True
    torch.mps.synchronize()
    ready = perf_counter()
    stats = dict(model=MODEL.name, torch=torch.__version__, transformers=transformers.__version__,
                 device='mps', dtype=str(model.dtype), batch_size=batch_size,
                 processor=type(proc.image_processor).__name__,
                 generation=model.generation_config.to_diff_dict(), num_beams=4,
                 load_seconds=ready-load_start, stages=[])
    print(stats, flush=True)
    results = {}
    for stage in (rows[:190], rows[190:]):
        if not stage:
            continue
        start = perf_counter()
        pending = []
        predictions = {}
        for key, path in stage:
            crops = pieces(path)
            predictions[key] = [None] * len(crops)
            pending.extend((key, i, crop) for i, crop in enumerate(crops))
        pending.sort(key=lambda p: p[2].shape[1] / p[2].shape[0])
        for pos in range(0, len(pending), batch_size):
            batch = pending[pos:pos + batch_size]
            pixels = proc([crop for _, _, crop in batch], return_tensors='pt').pixel_values
            output = model.generate(pixels.to('mps'), num_beams=4, output_scores=True,
                                    return_dict_in_generate=True)
            scores = output.sequences_scores.exp().clamp(0, 1).cpu().tolist()
            texts = proc.batch_decode(output.sequences.cpu(), skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
            for (key, i, _), text, score in zip(batch, texts, scores, strict=True):
                predictions[key][i] = text, score
            print(f'{pos+len(batch)}/{len(pending)} crops, {output.sequences.shape[1]} tokens, '
                  f'{perf_counter()-start:.2f}s', flush=True)
            del output
        for key, parts in predictions.items():
            results[key] = dict(text=' '.join(text for text, _ in parts),
                                confidence=sum(score for _, score in parts) / len(parts))
        torch.mps.synchronize()
        end = perf_counter()
        save(ROOT / 'C4.json', results)
        stats['stages'].append(dict(lines=len(stage), crops=len(pending), seconds=end-start,
                                    cumulative_lines=len(results), elapsed_seconds=end-START,
                                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        save(WORK / 'timing.json', stats)
        print(stats['stages'][-1], flush=True)


if __name__ == '__main__':
    main()
