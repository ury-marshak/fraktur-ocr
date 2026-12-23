"""Shared width-10 Rust CTC search and line-level uncertainty signals."""
from functools import cache
import importlib.util
from itertools import product
from math import log, prod
from pathlib import Path

import numpy as np


@cache
def rust_module():
    path = Path('tmp/port/eynollah_ctc.so').resolve()
    message = 'Rebuild the Rust decoder: (source kraken-env.sh && bash scripts/build_ctc.sh)'
    if not path.is_file():
        raise RuntimeError(message)
    spec = importlib.util.spec_from_file_location('eynollah_ctc', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module.Decoder, 'analyze'):
        raise RuntimeError(message)
    return module


def analyze(decoder, probs, lengths=None):
    probs = np.ascontiguousarray(probs, dtype=np.float32)
    if lengths is None:
        lengths = [probs.shape[1]] * len(probs)
    for frames, (mean, peak, paths) in zip(lengths, decoder.analyze(probs, lengths), strict=True):
        if not paths:
            raise ValueError('No valid CTC hypotheses')
        best = paths[0][1]
        yield dict(frames=frames, mean_entropy_bits=mean, max_entropy_bits=peak,
                   paths=[(text, score / best) for text, score in paths])


def combine(pieces):
    """Join independent split-line beams; keep the best path per raw string."""
    frames = sum(p['frames'] for p in pieces)
    scores = {}
    for combination in product(*(p['paths'] for p in pieces)):
        text = ' '.join(t for t, _ in combination)
        ratio = prod(r for _, r in combination)
        if ratio > scores.get(text, 0):
            scores[text] = ratio
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    alternatives = [dict(text=text, score_ratio=ratio, log_gap=-log(ratio))
                    for text, ratio in ranked[1:6]]
    return ranked[0][0], dict(
        frames=frames,
        mean_entropy_bits=sum(p['frames'] * p['mean_entropy_bits'] for p in pieces) / frames,
        max_entropy_bits=max(p['max_entropy_bits'] for p in pieces),
        runner_up_ratio=alternatives[0]['score_ratio'] if alternatives else None,
        alternatives=alternatives)
