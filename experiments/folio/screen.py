"""Local, read-only Phase M geometry screen. Run from repository root."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from detect_lines import LineDetector

OUT = Path('tmp/folio')


def compare(a, b):
    a = np.asarray(a)[:, None, :]
    b = np.asarray(b).reshape(1, -1, 4)
    size = lambda x: x[..., 2:] - x[..., :2]
    overlap = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]))
    inter = overlap.prod(-1)
    iou = inter / (size(a).prod(-1) + size(b).prod(-1) - inter)
    paired = maximum_bipartite_matching(csr_matrix(iou >= .5), perm_type='column')
    # Require horizontal support and close vertical centers to avoid neighboring rows.
    dy = abs(a[..., 1]+a[..., 3]-b[..., 1]-b[..., 3])/2
    edges = (overlap[..., 0] >= .5*np.minimum(size(a), size(b))[..., 0]) & (dy <= .4*np.maximum(size(a), size(b))[..., 1])
    return int((paired >= 0).sum()), edges


def main():
    detector = LineDetector(threads=2)
    sheet = Image.new('RGB', (1100, 2000), 'white')
    pen = ImageDraw.Draw(sheet)
    print('page frozen folio IoU50 frozenOnly folioOnly oneMany manyOne')
    wide = Image.new('RGB',(1000,1600),'white')
    k = 0
    for path in sorted(Path('tmp/phase-m').glob('page??')):
        data = json.loads((path/'reading.json').read_text())
        ids = list(data['rows'])
        a = [data['rows'][i]['box'] for i in ids]
        with Image.open(path/'scan.jpg') as im:
            assert im.size == (data['width'], data['height'])
            b = detector(im)
            pairs, edges = compare(a, b)
            links = {i: np.flatnonzero(row).tolist() for i,row in zip(ids,edges)}
            (OUT/(path.name+'-links.json')).write_text(json.dumps(dict(boxes=b, links=links)))
            r,c = edges.sum(1),edges.sum(0)
            print(path.name,len(a),len(b),pairs,sum(r==0),sum(c==0),sum(r>1),sum(c>1))
            for i in np.flatnonzero(c==0):
                l,t,u,v = b[i]
                if u-l < 5*(v-t): continue
                crop = im.crop((l,t,u,v)); crop.thumbnail((390,36))
                x,y = k//40*500,k%40*40
                ImageDraw.Draw(wide).text((x,y),f'{path.name} B{i}',fill='black')
                wide.paste(crop,(x+100,y)); k += 1
            if path.name[-2:] not in ['09','10','19','21']: continue
            x = ['09','10','19','21'].index(path.name[-2:])*275
            groups = [('B',b,c==0),('A',a,r==0),('S',a,r>1),('J',b,c>1)]
            for g,(label,boxes,mask) in enumerate(groups):
                for j,i in enumerate(np.flatnonzero(mask)[:10]):
                    l,t,u,v=boxes[i]
                    crop=im.crop((l,t,u,v)); crop.thumbnail((268,33))
                    y=500*g+j*50
                    sheet.paste(crop,(x,y+15)); pen.text((x,y),path.name+label+str(ids[i] if label in 'AS' else i),fill='black')
    wide.save(OUT/'wide.jpg',quality=94)
    sheet.save(OUT/'audit.jpg',quality=94)


if __name__ == '__main__':
    main()
