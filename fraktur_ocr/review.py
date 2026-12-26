"""Compare paired OCR readings without choosing a winner or editing the raw text."""
import base64
import re
from difflib import SequenceMatcher
from html import escape
from io import BytesIO


def normalize(text):
    text = ' '.join(text.replace('ſ', 's').replace('⸗', '-').replace('--', '—').split())
    text = re.sub(r'(?<=\d) +(?=[¼½¾])', '', text)
    return re.sub(r'(?<=\d) *— *(?=\d)', '—', text)


def compare(german_print, eynollah):
    a, b = normalize(german_print), normalize(eynollah)
    edits = [dict(german_print=[i, j], eynollah=[k, l])
             for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
             if op != 'equal']
    return dict(raw=dict(german_print=german_print, eynollah=eynollah),
                normalized=dict(german_print=a, eynollah=b), conflict=bool(edits), edits=edits)


def highlighted(row, key):
    text = row['normalized'][key]
    parts, pos = [], 0
    for edit in row['edits']:
        start, end = edit[key]
        parts.extend([escape(text[pos:start]), '<mark>', escape(text[start:end]) or '∅', '</mark>'])
        pos = end
    return ''.join(parts) + escape(text[pos:])


def beam_details(signal):
    ratio = signal['runner_up_ratio']
    close = 'none' if ratio is None else f'{ratio:.3g}×'
    out = [f'<details><summary>Runner-up: {close} · entropy (mean / max): '
           f'{signal["mean_entropy_bits"]:.4f} / {signal["max_entropy_bits"]:.4f} bits</summary>']
    for alt in signal['alternatives']:
        out.append(f'<div>{alt["score_ratio"]:.4g}× · gap {alt["log_gap"]:.3f} · '
                   f'{escape(alt["text"])}</div>')
    return ''.join(out) + '</details>'


def report(name, rows, lines):
    from PIL import Image
    count = sum(r['conflict'] for r in rows)
    out = ['''<!doctype html><meta charset="utf-8"><title>OCR review</title>
<style>body{max-width:1100px;margin:auto;padding:1em;font:16px system-ui}article{border-top:1px solid #aaa;padding:1em 0}img{max-width:100%;display:block;margin:.6em 0}div{white-space:pre-wrap;overflow-wrap:anywhere}mark{background:#ffd487}input:checked~article.same{display:none}</style>''',
           f'<h1>{escape(name)}</h1><p>{count} conflicts / {len(rows)} lines. Highlighted differences use normalized text. ∅ denotes a gap.</p>']
    if rows and rows[0].get('ctc'):
        out.append('<p>Expand a runner-up to see raw alternatives. Scores are relative to the winner, '
                   'not correctness probabilities. Near 1× (log gap near zero) means a close call. '
                   'Entropy measures uncertainty per CTC frame, including blank.</p>'
                   '<label>Order: <select onchange="orderLines(this.value)">'
                   '<option value="line">Page order</option><option value="ratio">Closest runner-up</option>'
                   '<option value="mean">Highest mean entropy</option>'
                   '<option value="peak">Highest peak entropy</option></select></label> '
                   '<script>function orderLines(k){const a=[...document.querySelectorAll("article")];'
                   'a.sort((x,y)=>y.dataset[k]-x.dataset[k]||x.dataset.id-y.dataset.id);'
                   'for(const el of a)document.body.append(el)}</script>')
    if not rows:
        out.append('<strong>No text lines detected. Check the page manually.</strong>')
    if count:
        out.append('<input id="only" type="checkbox" checked><label for="only"> Conflicts only</label>')
    for row, (_, _, _, raw) in zip(rows, lines, strict=True):
        buf = BytesIO()
        Image.fromarray(raw).save(buf, format='PNG')
        image = base64.b64encode(buf.getvalue()).decode()
        kind = 'conflict' if row['conflict'] else 'same'
        signals = [v for v in row.get('ctc', {}).values() if v]
        ratio = max((v['runner_up_ratio'] or 0 for v in signals), default=0)
        mean = max((v['mean_entropy_bits'] for v in signals), default=0)
        peak = max((v['max_entropy_bits'] for v in signals), default=0)
        out.append(f'<article data-id="{row["id"]}" data-line="{-row["id"]}" data-ratio="{ratio}" '
                   f'data-mean="{mean}" data-peak="{peak}" class="{kind}" id="line-{row["id"]}">#{row["id"]} · Region {row["region"]} · {kind}'
                   f'<img alt="Original grayscale crop" src="data:image/png;base64,{image}">')
        for key, label in [('german_print', 'German Print'), ('eynollah', 'Eynollah')]:
            out.append(f'<div><b>{label}:</b> {highlighted(row, key)}</div>')
            if signal := row.get('ctc', {}).get(key):
                out.append(beam_details(signal))
        for date, reading in row.get('bonn', {}).items():
            out.append(f'<div><b>Bonn {escape(date)} (levels, review only):</b> {escape(reading["raw"])}</div>')
            out.append(beam_details(reading['ctc']))
        out.append('<details><summary>Raw readings</summary>')
        for text in row['raw'].values():
            out.append(f'<div>{escape(text)}</div>')
        out.append('</details></article>')
    return '\n'.join(out)
