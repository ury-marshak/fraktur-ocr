"""Run one Eynollah CNN-RNN SavedModel per process after sourcing kraken-env.sh."""
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path('tmp/expC')
WORK = ROOT / 'cnn'
sys.path.insert(0, str(WORK / 'deps'))

import cv2
import numpy as np
import tensorflow as tf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

MODELS = {'C2': 'cnnrnn__degraded_20250805', 'C3': 'cnnrnn_20250930'}
BATCH = 64


def save(path, data):
    temp = WORK / (path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


# Eynollah 541c7486, run_cnn and utils/utils_ocr.py, starting at the crop stage.
def split_point(img, height):
    h, w = img.shape[:2]
    if w * height / h < 750:
        return None
    profile = gaussian_filter1d(img[:, :, 0].sum(axis=0), 3)
    peaks, _ = find_peaks(profile, height=0)
    if len(peaks) > 70:
        margin = int(0.06 * w)
        center = peaks[(peaks > int(w / 2 - margin)) & (peaks < int(w / 2 + margin))]
        if center.size:
            return center[np.argmax(profile[center])]
    return None


def normalize(img, height, width):
    h, w = img.shape[:2]
    target = min(int((height / h) * w), width) or w
    canvas = np.full((height, width, 3), 255, np.uint8)
    canvas[:, :target] = cv2.resize(img, (target, height), interpolation=cv2.INTER_NEAREST)
    return (canvas / 255.).astype(np.float32)


def prepare(path, height, width):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    # The input is an already cropped grayscale PNG, without a binary page.
    _, mask = cv2.threshold(img[:, :, 0], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cut = split_point(img, height)
    regions = [slice(None, cut), slice(cut, None)] if cut else [slice(None)]
    return [(normalize(img[:, s], height, width), normalize(binary[:, s], height, width))
            for s in regions]


def predict(fn, rgb, binary):
    signature = fn.structured_input_signature[1]
    if 'image_bin' in signature:
        result = fn(image=tf.constant(rgb), image_bin=tf.constant(binary))
        chars = next(v for v in result.values() if v.dtype == tf.string)
        prob = next(v for v in result.values() if v.dtype != tf.string)
        return chars.numpy(), prob.numpy().reshape(-1)
    # The degraded archive is a training graph. Its CTCLayer returns the
    # softmax unchanged; mirror upstream cnn_rnn_ocr_model4inference.
    both = tf.constant(np.concatenate([rgb, binary]))
    result = fn(image=both, label=tf.ones([len(both), 1], signature['label'].dtype))
    raw, bw = tf.split(next(iter(result.values())), 2)
    steps = raw.shape[1]
    logits = tf.math.log(tf.transpose((raw + bw) / 2, [1, 0, 2]) + 1e-7)
    decoded, logp = tf.nn.ctc_beam_search_decoder(logits, tf.fill([len(rgb)],steps), beam_width=10)
    indices = tf.sparse.to_dense(decoded[0], default_value=0).numpy()
    voc = json.loads((Path('models/models_eynollah') / 'characters_org.txt').read_text())
    lookup = np.array([b'']+[v.encode() for v in voc]+[b'',b''], dtype=object)
    return lookup[indices], tf.exp(-logp[:,0]/steps).numpy()


def run(name):
    start = perf_counter()
    lines = [(r['id'], r['path']) for r in json.loads((ROOT / 'manifest.json').read_text())]
    assert len(set(key for key, _ in lines)) == len(lines) >= 190
    path = Path('models/models_eynollah') / ('model_eynollah_ocr_' + MODELS[name])
    from concurrent.futures import ThreadPoolExecutor
    from expc_nhwc import cpu_graph
    if name=='C2':path=cpu_graph(path,WORK/'cpu')
    pool=ThreadPoolExecutor(8)
    model = tf.saved_model.load(str(path))
    fn = model.signatures['serving_default']
    _, height, width, _ = fn.structured_input_signature[1]['image'].shape
    stats = dict(model=str(path), tensorflow=tf.__version__, batch=BATCH,
                 signatures={k: str(v.structured_input_signature) + ' -> ' + str(v.structured_outputs)
                             for k, v in model.signatures.items()},
                 load_s=perf_counter() - start, checkpoints=[])
    print(stats, flush=True)
    results = {}
    elapsed = 0.
    pieces = 0
    for group in (lines[:190], lines[190:]):
        inputs, keys = [], []
        for i, (key, png) in enumerate(group):
            parts = prepare(png, height, width)
            inputs.extend(parts)
            keys.extend([key] * len(parts))
            if len(inputs) < BATCH and i + 1 < len(group):
                continue
            rgb, binary = map(np.stack, zip(*inputs))
            before = perf_counter()
            jobs=[pool.submit(predict,fn,rgb[j:j+8],binary[j:j+8]) for j in range(0,len(rgb),8)]
            batches=[job.result() for job in jobs]
            pred=[row for chars,_ in batches for row in chars]
            prob=np.concatenate([s for _,s in batches])
            print(name,len(results)+len(set(keys)),round(perf_counter()-start,2),flush=True)
            elapsed += perf_counter() - before
            for k, chars, score in zip(keys, pred, prob, strict=True):
                text = b''.join(c for c in chars.tolist() if c != b'[UNK]').decode('utf-8')
                if k in results:
                    text = results[k]['text'] + ' ' + text
                    score = (results[k]['confidence'] + float(score)) / 2
                results[k] = dict(text=text, confidence=float(score))
            pieces += len(inputs)
            inputs.clear()
            keys.clear()
        save(ROOT / f'{name}.json', results)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats['checkpoints'].append(dict(lines=len(results), pieces=pieces, inference_s=elapsed,
                                         wall_s=perf_counter() - start,
                                         peak_rss_bytes=rss if sys.platform == 'darwin' else rss * 1024))
        save(WORK / f'{name}.timing.json', stats)
        print(stats['checkpoints'][-1], flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
