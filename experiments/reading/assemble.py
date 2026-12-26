"""Apply auditable scan readings and stitch OCR lines into source-linked passages."""
from collections import Counter
from pathlib import Path
import re

from .prepare import OUT, SRC, MARK, key, read, save, write_queue


def answers(stage):
    return {k:v for f in (OUT/stage).glob('answers*.json') for k,v in read(f).items()}


def apply_ledger(plan, ledger, source_hash, decisions):
    if ledger and ledger['source_sha256'] != source_hash:
        raise ValueError('Review ledger belongs to another scan')
    for i, row in plan['rows'].items():
        if i in plan['numbers']:
            row['context_vote'] = decisions[plan['numbers'][i]]
        entry = ledger.get('lines', {}).get(i)
        if entry:
            if (row['box'], row['text']) != (entry['box'], entry['original']):
                raise ValueError(f'Stale review: {i}')
            row['status'] = entry['status']
            if 'note' in entry:
                row['note'] = entry['note']
            row['text'] = entry.get('reading', row['text'])
        elif i in plan['numbers']:
            row['status'] = 'uncertain'


def action(a, b, edge, decisions):
    left, right = a['text'], b['text']
    cross = a['unit'] != b['unit']
    marked = bool(re.search(r'[a-zäöüß]'+MARK+'$', left, re.I))
    choice, confidence = edge['action'], 1.
    if choice == 'ask':
        vote = decisions[edge['key']]
        choice = vote['choice']
        confidence = vote['probabilities'][choice]
        if cross:
            # Require positive linguistic evidence, especially across intervening captions.
            score = vote['probabilities']['fuse'] + vote['probabilities']['hyphen'] if marked else confidence
            if marked:
                minimum = .88 if edge['skipped'] else .75
            elif edge['skipped']:
                minimum = .81 if right[:1].islower() and edge['skipped'] == 1 else .93
            else:
                minimum = .80
            if score < minimum:
                return 'split', confidence
    if re.match(r'(?:Bezugsquelle[n]?|Normalschnitte)\b', right):
        return 'split', confidence
    if not cross and (re.search(r'Nr\.\s*\d+,$', left) and right.startswith('Fig.') or
                      re.search(r'(?:schneidebogen|schneidebog|schneideb)\.?$', left, re.I) and
                      re.match(r'Nr\.', right) or re.search(r'Nr\.\s*\d+\.$', left)):
        return 'space', confidence
    if right.startswith('(Fortsetzung '):
        return 'split', confidence
    if not cross and marked and right[:1].islower() and not re.match(r'(?:und|oder|bzw|wie)\b',right):
        return 'fuse', confidence
    if re.match(r'(?:Fig|Nr)\.\s*\d',right) and re.search(r'[.)]$',left) and not re.search(r'(?:Abb|Fig|Nr|Zuschneideb|u)\.$',left):
        return 'split', confidence
    if not cross and edge['action']=='fuse' and not marked:
        return 'space', confidence
    if choice == 'split':
        return choice, confidence
    if marked and right[:1].islower() and not re.match(r'(?:und|oder|bzw|wie)\b',right):
        return 'fuse', confidence
    if not (left[-1:].isalpha() or marked) or not right[:1].isalpha():
        return 'space', confidence
    if not marked and choice in ('hyphen','fuse') and confidence < .85:
        return 'space', confidence
    return choice, confidence


def concatenate(text, word, method):
    if method in ('fuse', 'hyphen'):
        return re.sub(MARK+'$', '', text) + ('-' if method == 'hyphen' else '') + word
    return (text+' '+word).strip()


def assemble(plan, decisions):
    rows = {int(i):r for i,r in plan['rows'].items()}
    accepted, prev = {}, set()
    candidates = []
    for e in plan['edges']:
        i, j = e['left'], e['right']
        method, score = action(rows[i], rows[j], e, decisions)
        if method != 'split':
            candidates.append(dict(**e, method=method, score=score, cross=rows[i]['unit']!=rows[j]['unit']))
    # Paths advance in run order. Decide contested seams once, never duplicate text.
    for edge in sorted(candidates, key=lambda e:(e['cross'], -e['score'], e['skipped'])):
        i, j = edge['left'], edge['right']
        if i not in accepted and j not in prev:
            accepted[i] = edge
            prev.add(j)
    result = []
    for run in plan['runs']:
        for start in run:
            if start in prev:
                continue
            i, ids, seams = start, [start], []
            text = rows[start]['text']
            while i in accepted:
                seam = accepted[i]
                seams.append(seam)
                i = seam['right']
                ids.append(i)
                text = concatenate(text, rows[i]['text'], seam['method'])
            text = re.sub(r'\s+', ' ', text.replace('⸗','-').replace('¬','-'))
            text = re.sub(r'(?<=\d)\s*[-—–]{1,2}\s*(?=\d)', '–', text)
            result.append(dict(id=start, lines=ids, text=text, seams=seams))
    if sorted(i for p in result for i in p['lines']) != sorted(rows):
        raise ValueError('Passage coverage mismatch')
    return result


if __name__ == '__main__':
    decisions = answers('links')
    ledger = read(Path(__file__).with_name('feb1913.json'))
    jobs, counts = {}, Counter()
    for f in sorted(OUT.glob('page*/plan.json')):
        page = f.parent.name
        plan = read(f)
        trace = read(SRC/page/'trace.json')
        apply_ledger(plan, ledger.get(page, {}), trace['source_sha256'], decisions)
        passages = assemble(plan, decisions)
        for p in passages:
            state = dict(text=p['text'][:900], pattern_sheet=trace['segmentation']=='quarters')
            p['role_key'] = key('role', state)
            jobs[p['role_key']] = state
            counts.update(e['method'] for e in p['seams'])
            counts['cross'] += sum(e['cross'] for e in p['seams'])
        save(f.parent/'draft.json', dict(width=trace['width'],height=trace['height'],sha256=trace['source_sha256'],
                                         rows=plan['rows'], passages=passages))
        print(page, len(plan['rows']), len(passages))
    print(counts)
    write_queue(OUT/'roles', jobs)
