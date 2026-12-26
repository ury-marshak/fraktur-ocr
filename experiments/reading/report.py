"""Build the offline reading edition and a separate reviewable transfer format."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import shutil

from .assemble import answers
from .context import packets
from .prepare import OUT, SRC, read, save
import json


REF = re.compile(r'\b(Nr|Abb|Fig)\.\s*(\d{1,3})(?!\d)(?:\s*(?:–|bis)\s*(\d{1,3})(?!\d))?')


def references(text):
    for m in REF.finditer(text):
        prefix = text[:m.start()].rstrip()
        if m[1] == 'Nr' and re.search(r'Zuschneide\w*\.?$', prefix, re.I):
            kind = 'sheet'
        elif m[1] == 'Nr' and (not prefix or prefix.endswith(('—','.', '|'))):
            kind = 'item'
        else:
            kind = m[1]
        start, end = int(m[2]), int(m[3] or m[2])
        numbers = list(range(start, end+1)) if 0 <= end-start <= 15 else [start]
        yield dict(type=kind, label=m[0], numbers=numbers, offset=m.start())


def paragraphs(passage, rows):
    """Subdivide at printed item breaks, including multiple entries per OCR line."""
    text = passage['text']
    starts = [0] + [m.start() for m in re.finditer(r'(?<=\.)\s+(?=—\s*(?:Nr\.|Die |Der |Das |Von ))', text)]
    # A normalized numeric range can change string length. Align offsets by
    # ordinal letters/digits instead; joining never removes alphanumerics.
    positions = [j for j, c in enumerate(text) if c.isalnum()]
    spans, pos = [], 0
    for i in passage['lines']:
        size = sum(c.isalnum() for c in rows[str(i)]['text'])
        if size:
            spans.append((i, positions[pos], positions[pos+size-1]+1))
        pos += size
    assert pos == len(positions)
    for a, b in zip(starts, starts[1:]+[len(text)]):
        while a < b and text[a].isspace():
            a += 1
        yield dict(start=a, end=b, text=text[a:b], lines=[i for i,l,r in spans if l < b and r > a])


def connect(pages):
    # Matching printed identifiers indicate candidates, not proof of identity.
    items, figs = defaultdict(set), defaultdict(set)
    for page, data in pages.items():
        for p in data['passages']:
            if data['sheet']:
                # Multiple legends can share a passage. Index actual starts of
                # source lines, not arbitrary prose mentioning a figure.
                for i in p['lines']:
                    line = data['rows'][str(i)]
                    for ref in references(line['text']):
                        if ref['type'] == 'Fig' and ref['offset'] == 0:
                            for n in ref['numbers']:
                                figs[n].add((page,p['id'],i))
            p['address'] = f"{page}.{p['id']}"
            p['references'] = list(references(p['text']))
            for ref in p['references']:
                for n in ref['numbers']:
                    if ref['type'] == 'item' and p['role'] in ('body','caption','pattern'):
                        items[page,n].add(p['address'])
    for page, data in pages.items():
        for p in data['passages']:
            for ref in p['references']:
                dest = set()
                for n in ref['numbers']:
                    if ref['type'] == 'Fig' and not data['sheet']:
                        for scan, pid, line in sorted(figs[n]):
                            address = f'{scan}.{pid}'
                            dest.add(address)
                            ref.setdefault('targets', {}).setdefault(address, []).append(line)
                    if ref['type'] in ('Nr', 'Abb'):
                        dest.update(items[page,n])
                ref['candidates'] = sorted(dest-{p['address']})


def build():
    roles = answers('roles')
    pages, counts = {}, Counter()
    for path in sorted(OUT.glob('page*/draft.json')):
        page = path.parent.name
        doc = read(path)
        doc['sheet'] = read(SRC/page/'trace.json')['segmentation'] == 'quarters'
        pages[page] = doc
        shutil.copyfile(SRC/page/'levels.jpg', path.parent/'scan.jpg')
        for p in doc['passages']:
            vote = roles[p['role_key']]
            p['role'] = vote['choice']
            p['role_probability'] = vote['probabilities'][vote['choice']]
            p['paragraphs'] = list(paragraphs(p, doc['rows']))
            counts['paragraphs'] += len(p['paragraphs'])
            p['units'] = list(dict.fromkeys(doc['rows'][str(i)]['unit'] for i in p['lines']))
            counts['passages'] += 1
            counts['cross-unit joins'] += len(p['units'])-1
            counts['lines'] += len(p['lines'])
        counts.update(r['status'] for r in doc['rows'].values() if 'context_vote' in r)
    connect(pages)
    with (OUT/'translation-input.jsonl').open('w') as stream:
        for packet in packets(pages):
            stream.write(json.dumps(packet,ensure_ascii=False)+'\n')
    for page, data in pages.items():
        save(OUT/page/'reading.json', data)
        (OUT/page/'reading.txt').write_text('\n\n'.join(part['text'] for p in data['passages'] for part in p['paragraphs'])+'\n')
        counts['linked references'] += sum(bool(ref['candidates']) for p in data['passages'] for ref in p['references'])
    template = Path(__file__).with_name('viewer.html').read_text()
    template = template.replace('/*SCAN_CONTROLS*/', (Path(__file__).parents[1]/'scan_controls.js').read_text())
    payload = json.dumps(pages, ensure_ascii=False, separators=(',', ':')).replace('<','\\u003c')
    (OUT/'index.html').write_text(template.replace('/*DATA*/', payload))
    save(OUT/'summary.json', counts)
    print(counts)


if __name__ == '__main__':
    build()
