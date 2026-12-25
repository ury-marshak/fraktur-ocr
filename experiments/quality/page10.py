"""Small diagnostic, not a held-out estimate. Compare the same ten paired rows."""
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

# Transcribed from native scan x=228..536 and 2212..2582, y=419..688.
REFERENCE = [
    ('des offenen Hemdes', 'Nabelband Abb 7'),
    ('Abb 2 das nach', 'ist an einem Ende'),
    ('Fig 139 u 140 nach', 'ein 11 cm im Qua'),
    ('Maßangabe', 'drat messender dop'),
    ('der Schnitt', 'pelter Stoffteil auf'),
    ('übersicht', 'gesteppt Die Leib'),
    ('Fig 141 zu', 'binde Abb 8 ist aus'),
    ('zuschneiden', 'feinem doppeltem'),
    ('ist Den Quer', 'Flanell nach Fig 51'),
    ('rand des vor', 'bis 52 zuzuschneiden'),
]


def clean(text):
    return ''.join(c for c in text.replace('ſ', 's').lower() if c.isalnum())


if __name__ == '__main__':
    ref = [clean(l+r) for l, r in REFERENCE]
    for phase in ('k', 'l'):
        page = json.loads(Path(f'tmp/phase-{phase}/page10/trace.json').read_text())
        # Concatenate left and right in the old join order so reading-order
        # improvements do not influence recognition error counts.
        for model in ('eynollah', 'german_print'):
            lines = [l for l in page['lines'] if 412 < l['box'][1] < 681]
            pairs = [[l] for l in lines] if phase == 'k' else zip(lines[:10], lines[10:], strict=True)
            readings = [clean(''.join(l['raw'][model] for l in pair)) for pair in pairs]
            errors = sum(Levenshtein.distance(a, b) for a, b in zip(ref, readings, strict=True))
            print(phase, model, errors, '/', sum(map(len, ref)))
