"""Contrast graph candidates with line-end geometry + local separators."""
import json
from statistics import median
from pathlib import Path
import cv2
from probe import OUT, read


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(a[2]-a[0], b[2]-b[0])


def rule(im, a, b, h):
    # Look for a straight dark run between line centers near the overlap.
    x = (max(a[0], b[0]) + min(a[2], b[2])) // 2
    patch = im[(a[1]+a[3])//2:(b[1]+b[3])//2, max(0, x-5*h):x+5*h]
    if patch.size == 0:
        return False
    dark = cv2.threshold(patch, 160, 255, cv2.THRESH_BINARY_INV)[1]
    for op, width in [(cv2.MORPH_CLOSE, 3), (cv2.MORPH_OPEN, 6*h)]:
        dark = cv2.morphologyEx(dark, op, cv2.getStructuringElement(cv2.MORPH_RECT, (width, 1)),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return bool(dark.any())


def gutter(left, right, h):
    # Moving corridor, not a single x cut. Ignore sparse spanning headings.
    gaps = []
    for a in left:
        y = (a[1]+a[3])/2
        xs = [b[0] for b in right if b[1]-h/3 <= y <= b[3]+h/3]
        if xs:
            gaps.append(min(xs)-a[2])
    return len(gaps) >= 5 and sum(g > h/2 for g in gaps) >= .8*len(gaps)


def local(units, im):
    boxes = [[r['box'] for r in unit] for unit in units]
    h = int(median(v-y for u in boxes for x,y,z,v in u))
    plain, adapted, blocked, resets, no_rule = [], [], [], [], []
    for i, left in enumerate(boxes):
        a = left[-1]
        down, clear, across = [], [], []
        for j, right in enumerate(boxes):
            if i == j:
                continue
            b = right[0]
            gap = b[1]-a[3]
            if -h/2 <= gap <= 2*h and overlap(a,b) >= .5:
                down.append((gap,j))
                if rule(im,a,b,h):
                    blocked.append([i,j])
                else:
                    clear.append((gap,j))
            if b[1] < a[1] and gutter(left,right,h):
                across.append((median(r[0] for r in right),j))
        if down:
            plain.append([i,min(down)[1]])
        elif across:
            no_rule.append([i,min(across)[1]])
        if clear:
            adapted.append([i,min(clear)[1]])
        elif across:
            resets.append([i,min(across)[1]])
    return dict(down=plain, no_rule=plain+no_rule, veto=blocked, resets=resets, local=adapted+resets)


def check(root):
    data, units = read(Path('tmp/phase-m')/root.name)
    g = json.loads((root/'graph.json').read_text())
    im = cv2.imread(str(root/'scan.jpg'),cv2.IMREAD_GRAYSCALE)
    assert im.shape == (data['height'],data['width'])
    idx = {r['id']:i for i,u in enumerate(units) for r in u}
    edges = dict(author=g['links'], sequence=[[i,i+1] for i in range(len(units)-1)], **local(units,im))
    matches = []
    for p in data['passages']:
        for e in p['seams']:
            if not e['cross']:
                continue
            a,b = e['left'],e['right']
            i,j = idx[a],idx[b]
            assert units[i][-1]['id'] == a and units[j][0]['id'] == b
            yes = [name for name,pairs in edges.items() if [i,j] in pairs]
            if str(i) not in g['signs'] or str(j) not in g['signs']:
                yes.append('filtered')
            matches.append([a,b,yes])
    def lines(pair):
        i,j = pair
        return [units[i][-1]['id'], units[j][0]['id']]
    out = dict(matches=matches, edges={k:[lines(p) for p in pairs] for k,pairs in edges.items()})
    (root/'check.json').write_text(json.dumps(out,indent=2))
    print(root.name,len(matches),'M; hits/proposed',*(f'{k}:{sum(k in m[2] for m in matches)}/{len(v)}' for k,v in edges.items()))
    print('veto',out['edges']['veto'],'reset',out['edges']['resets'])
    for m in matches:
        print(*m)


if __name__ == '__main__':
    for root in sorted(OUT.glob('page??')):
        check(root)
