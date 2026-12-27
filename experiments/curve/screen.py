"""Count edge-touching OCR rows and clustered conflicts; not a curl classifier."""
import csv
import json
from pathlib import Path

ROOT = Path('tmp/physical')
OUT = Path('tmp/curve')


def page(i, row):
    stem = Path(row['file']).stem
    record, = (ROOT / row['split'] / 'pages').glob(f'{stem}-*/000001/lines.json')
    return json.loads(record.read_text()), json.loads((ROOT/'admission'/f'{i}.json').read_text())


def screen():
    OUT.mkdir(exist_ok=True)
    with Path('tmp/corpus60/manifest.tsv').open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    output = []
    for i, row in enumerate(rows, 1):
        data, flags = page(i, row)
        width = data['width']
        for line in data['lines']:
            x, y, r, b = line['box']
            side = 'left' if x < width-r else 'right'
            offset = min(x, width-r)/width
            output.append(dict(row=i, split=row['split'], category=row['category'], id=line['id'],
                               zone=side if offset <= .05 else 'inside', y=y, height=b-y,
                               conflict=int(line['conflict']), held=int(not flags[str(line['id'])]['prose'])))
    with (OUT/'screen.tsv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=output[0], delimiter='\t')
        writer.writeheader()
        writer.writerows(output)
    ordinary = [r for r in output if r['category'] in ('prose','technical','wrap','fashion')]
    for split in ('development','validation'):
        for edge in (True,False):
            selected = [r for r in ordinary if r['split']==split and (r['zone']!='inside')==edge]
            print(split, 'edge' if edge else 'inside', len(selected), 'conflicts', sum(r['conflict'] for r in selected),
                  'held', sum(r['held'] for r in selected))
    for i in sorted({r['row'] for r in ordinary}):
        for side in ('left','right'):
            edge = [r for r in ordinary if r['row']==i and r['zone']==side]
            bad = [r for r in edge if r['conflict']]
            if len(bad)>=4:
                print(i, side, len(edge), len(bad), sum(r['held'] for r in edge), rows[i-1]['file'])


if __name__=='__main__':
    screen()
