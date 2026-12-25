"""L3: reconstruct local text flows without changing raw OCR order."""
from hashlib import sha256
import json
from pathlib import Path

from .blocks import evidence


def adjacent(a, b):
    x, y, r, s = a['box']
    l, t, u, v = b['box']
    h = max(s-y, v-t)
    # Allow successive fragments on a baseline and varying widths around art,
    # but stop at a column reset, major vertical gap or lateral jump.
    return -.6*h <= t-y and t-s <= 1.3*h and max(x, l)-min(r, u) <= 4*h


def units(page):
    """Follow each region independently; only bridge interruptions out of flow."""
    last = {}
    groups = []
    for i, row in enumerate(page['lines']):
        region = row['region']
        prev = last.get(region)
        if prev is not None:
            pos, group = prev
            prior = group[-1]
            # When OCR split the preceding baseline into two fragments,
            # the next line may start underneath the first rather than last.
            if len(group) > 1 and not adjacent(prior, row):
                x, y, r, b = prior['box']
                l, t, u, v = group[-2]['box']
                if min(v, b)-max(y, t) >= .6*max(b-y, v-t):
                    prior = {'box': [min(l,x), min(y,t), max(u,r), max(v,b)]}
            if adjacent(prior, row):
                # Do not silently jump across an inserted, substantive line
                # in the same column. Small punctuation stays a separate row.
                inserted = page['lines'][pos+1:i]
                if not any(any(c.isalnum() for c in mid['text']) and
                           adjacent(prior, mid) and adjacent(mid, row) for mid in inserted):
                    group.append(row)
                    last[region] = (i, group)
                    continue
        group = [row]
        groups.append(group)
        last[region] = (i, group)
    return groups


def windows(group):
    """Bound semantic context, not unit size; overlap across window edges."""
    count = (len(group)+11)//12
    for i in range(count):
        lo, hi = i*len(group)//count, (i+1)*len(group)//count
        focus = group[lo:hi]
        start = max(0, lo-2)
        context = group[start:hi+2]
        state = {'rows': [[l['normalized'][k] for k in ('german_print','eynollah')] for l in context],
                 'focus_indices': list(range(lo-start, hi-start))}
        key = sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:24]
        yield key, focus, state


def ask(rows):
    if all(not l['conflict'] and evidence(l)['strong'] for l in rows):
        return False
    return any(sum(c.isalnum() for c in s) >= 3 for l in rows for s in l['normalized'].values())


def classify_unit(group, decisions):
    """Keep doubtful readings for translation without treating them as safe ink."""
    signals = [evidence(l) for l in group]
    context = []
    for key, rows, _ in windows(group):
        if ask(rows):
            decision = decisions[key]
            label, prob = decision['choice'], decision['probabilities']['printed']
        elif all(evidence(l)['strong'] and not l['conflict'] for l in rows):
            label, prob = 'consensus', 1.
        else:
            label, prob = 'sparse', 0.
        context.extend([(key, label, prob)] * len(rows))

    # Permit strong agreement on long printed lines to compensate for one
    # uncertain recognizer. Never use a rescued fragment as a new anchor.
    anchors = [s['strong'] or (s['letters'] >= 20 and s['similarity'] >= .85 and
               s['gp'] < .085) for s in signals]
    for i, (row, s, (key, label, prob)) in enumerate(zip(group, signals, context, strict=True)):
        text = row['normalized']['eynollah']
        chars = sum(c.isalnum() for c in text)
        nearby = sum(anchors[max(0, i-2):i+3]) - anchors[i]
        # Local context crosses classifier window edges but not unit boundaries.
        supported = prob >= .75 and nearby >= 1
        exact = not row['conflict'] and s['gp'] < .12 and chars >= 2
        plausible = s['similarity'] >= .55 and s['gp'] < .12 and chars >= 2
        reference = exact and any(c.isdigit() for c in text)
        translate = chars > 0 and (anchors[i] or reference or
                    (prob >= .75 and (plausible or s['letters'] >= 5)) or
                    (supported and s['gp'] < .12) or (nearby >= 2 and plausible))
        # Preview only: a digit dispute remains an explicit editorial hold.
        replace = translate and prob >= .9 and nearby >= 1 and not s['numeric'] and (
            anchors[i] or (nearby >= 2 and s['similarity'] >= .85 and s['gp'] < .10 and chars >= 2))
        reasons = []
        if s['numeric']:
            reasons.append('digits')
        if not s['strong']:
            reasons.append('weak OCR')
        if prob < .75:
            reasons.append('uncertain context')
        yield dict(**s, block=key, semantic=label, printed=round(prob, 4),
                   prose=translate, replace=replace, review=reasons)


def annotate_units(folder, page, old):
    decisions = json.loads((folder/'l3-decisions.json').read_text())
    flags, records = {}, []
    for group in units(page):
        uid = f"R{group[0]['region']}.{group[0]['id']}"
        rows = []
        for l, s in zip(group, classify_unit(group, decisions), strict=True):
            prior = old[l['id']]
            s.update(unit=uid, search=prior['search'], previous=prior['prose'], added=s['prose'] and not prior['prose'],
                     lost=prior['prose'] and not s['prose'])
            if s['numeric']:
                s['alternative'] = l['raw']['german_print']
            flags[l['id']] = s
            rows.append(dict(id=l['id'], text=l['text'], translate=s['prose'],
                             review=s['review'], readings=l['raw'] if s['review'] else None))
        records.append(dict(unit=uid, region=group[0]['region'], lines=rows,
                            translation_input='\n'.join(l['text'] if l['translate'] else
                            f"[held line {l['id']}]" for l in rows) if any(l['translate'] for l in rows) else None))
    (folder/'units.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return flags


if __name__ == '__main__':
    for path in sorted(Path('tmp/phase-l').glob('page*/trace.json')):
        groups = units(json.loads(path.read_text()))
        queue = {key: state for g in groups for key, rows, state in windows(g) if ask(rows)}
        (path.parent/'l3-queue.json').write_text(json.dumps(queue, ensure_ascii=False))
        print(path.parent.name, len(groups), len(queue))
