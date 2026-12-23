"""OCR the two ANNO scans. Run with (source kraken-env.sh && python3 kraken_pages.py)."""
import json
import re
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import BBoxLine, Segmentation
from kraken.serialization import serialize
from kraken.tasks import RecognitionTaskModel
from enhance import enhance

# Reading order and text boundaries on 1000px-wide previews. Each zone is
# (name, top, (left, right, bottom), ...); widths change around artwork.
PAGES = {
'annoshow-plus': [
 ('page',53,(105,150,72)), ('title',53,(475,568,72)), ('issue',53,(700,940,73)),
 ('left',84,(99,393,269),(99,414,321),(99,275,474),(99,222,749),(99,327,768),(99,303,780),(99,287,800),(99,261,810),(99,249,842),(99,253,862),(99,263,882),(99,278,893),(99,295,913),(99,309,925),(99,324,944),(99,333,956),(99,346,972),(99,357,985),(99,206,1137)),
 ('106',468,(401,591,510)), ('middle',511,(401,590,665),(494,590,708)),
 ('right',84,(651,941,268),(621,941,332),(759,941,428)),
 ('107',430,(757,941,459)), ('skirt',459,(758,941,550),(783,941,891)),
 ('108–109',892,(765,943,941)), ('embroidery',941,(766,943,1036)),
 ('cap102',248,(447,600,300)), ('cap103',444,(278,403,468)),
 ('cap104a',413,(416,486,441)), ('cap104b',413,(554,608,448)), ('cap104c',448,(461,575,462)),
 ('cap105',465,(612,755,489)), ('cap106',704,(226,350,743)), ('cap107',712,(609,766,744)),
 ('cap108',1009,(486,749,1045)), ('cap110',1127,(212,324,1149)),
 ('cap111',1287,(134,328,1314)), ('cap112',1298,(385,715,1316)), ('cap113',1286,(745,922,1313))],
'annoshow-plus (1)': [
 ('page',34,(485,535,51)), ('upper',389,(367,670,539),(242,670,550),(242,778,666),(376,778,792),(376,606,844),(429,606,1214)),
 ('lower',1214,(425,605,1249)), ('cap7',525,(74,224,666)), ('cap12',303,(403,671,386)),
 ('cap15',553,(788,939,697)), ('cap21',699,(788,939,800)),
 ('cap23',1213,(86,414,1249)), ('cap25',1198,(612,729,1248)),
 ('cap26',1140,(793,935,1195)), ('cap27',1199,(737,935,1253)), ('credit',1250,(334,665,1267))]
}
root = Path('tmp/kraken')
torch.set_num_threads(3)


def layout(image, zones, *, min_spacing=7.6):
    scale = image.width / 1000
    ink = np.asarray(image) < 156
    for name, top, *bands in zones:
        y0 = round(top*scale)
        bounds = []
        for left, right, bottom in bands:
            bounds.extend([(round(left*scale), round(right*scale))] * (round(bottom*scale)-y0-len(bounds)))
        density = np.array([ink[y0+j,x:r].mean() for j,(x,r) in enumerate(bounds)])
        smooth = gaussian_filter1d(density, 1.05*scale)
        peaks = find_peaks(np.pad(smooth,1), distance=min_spacing*scale, height=.025, prominence=.017)[0]-1
        edges = [0]
        for a,b in zip(peaks,peaks[1:]):
            lo,hi = a+round((b-a)*.26), b-round((b-a)*.25)
            edges.append(min(range(lo,hi),key=lambda j: density[j]+.001*abs(j-(a+b)/2)))
        edges.append(len(bounds))
        for n,(p,a,b) in enumerate(zip(peaks.tolist(),edges,edges[1:]),1):
            x,r = bounds[p]
            a,b = max(a,p-round(7*scale))+y0,min(b,p+round(7*scale))+y0
            cols = np.flatnonzero(ink[a:b,x:r].sum(axis=0)>=3)
            if len(cols):
                yield BBoxLine(id=f'{name}_{n}',bbox=(max(x,x+int(cols[0])-2),a,min(r,x+int(cols[-1])+3),b))


def words(node, ink, box):
    x,y,r,b = box
    tokens = node.findall('{*}String')
    cuts = [x]
    for u,v in zip(tokens,tokens[1:]):
        lo = int(u.get('HPOS'))+int(u.get('WIDTH'))
        hi = int(v.get('HPOS'))
        mid = (lo+hi)//2
        cuts.append(min(range(max(x,lo), min(r,hi+1)), key=lambda j:(ink[y:b,j].sum(),abs(j-mid)), default=mid))
    cuts.append(r)
    for w,l,h in zip(tokens,cuts,cuts[1:]):
        yy,xx = np.nonzero(ink[y:b,l:h])
        extent = [l+int(xx.min()),y+int(yy.min()),l+int(xx.max())+1,y+int(yy.max())+1] if xx.size else [l,y,h,b]
        yield dict(text=w.get('CONTENT'),bbox=extent)


def deskew(im, slope):
    pivot = im.width * .51
    if slope:
        straight = im.transform(im.size, Image.Transform.AFFINE,
                                (1,0,0,slope,1,-pivot*slope), Image.Resampling.BICUBIC, fillcolor=255)
        scale = im.width / 1000
        for rect in [(365,300,674,539),(239,525,780,680),(374,666,780,797),
                     (374,790,607,850),(425,845,607,1249)]:
            region = tuple(round(x*scale) for x in rect)
            im.paste(straight.crop(region),region)
    return im


def run(stem,zones,models):
    source = Path(stem+'.jpeg')
    path = root / (stem+'-levels.png')
    if not path.exists() or path.stat().st_mtime < source.stat().st_mtime:
        path = enhance(source,root)
    im = Image.open(path).convert('L')
    out = root / stem
    out.mkdir(exist_ok=True)
    # The main article was printed at a different angle from the marginalia.
    # Keep x unchanged so the nonrectangular columns retain their widths.
    slope = .021 if stem.endswith('(1)') else 0
    pivot = im.width * .51
    def original(box, shifted):
        x,y,r,b = box
        if not shifted:
            return box
        return [x, int(y+slope*(x-pivot)), r, int(np.ceil(b+slope*(r-pivot)))]

    if slope:
        im = deskew(im, slope)
        path = out/'deskewed.png'
        im.save(path)
    ink = np.asarray(im)<156
    lines = list(layout(im,zones))
    preview = im.convert('RGB')
    draw = ImageDraw.Draw(preview)
    for i,line in enumerate(lines):
        draw.rectangle(line.bbox, outline=('red','blue')[i%2], width=2)
    preview.thumbnail((1300,1900))
    preview.save(out/'lines.png')
    seg = Segmentation(type='bbox', imagename=str(path),text_direction='horizontal-lr',script_detection=False,lines=lines)
    texts = []
    for name,model in models.items():
        config = model.resolve_config(RecognitionInferenceConfig(num_line_workers=0))
        preds = list(model.predict(im=im,segmentation=seg,config=config))
        xml = serialize(results=replace(seg,lines=preds),image_size=im.size,template='alto')
        (out/f'{name}.xml').write_text(xml)
        rows = []
        for node,pred,line in zip(ET.fromstring(xml).findall('.//{*}TextLine'),preds,lines,strict=True):
            shifted = slope and line.id.startswith(('upper_', 'lower_', 'cap12_'))
            tokens = list(words(node,ink,line.bbox))
            for token in tokens:
                token['bbox'] = original(token['bbox'], shifted)
            rows.append(dict(id=line.id,bbox=original(line.bbox, shifted),text=pred.prediction,words=tokens))
        (out/f'{name}.json').write_text(json.dumps(dict(image=str(source),size=im.size,model=name,lines=rows),ensure_ascii=False,indent=2))
        text = [row['text'] for row in rows]
        texts.append(text)
        (out/f'{name}.txt').write_text('\n'.join(text)+'\n')
        print(stem,name,len(rows),sum(len(r['words']) for r in rows),'words',flush=True)
    diff = [f'{line.id}\t{a}\t{b}' for line,a,b in zip(lines,*texts) if a!=b]
    (out/'differences.tsv').write_text('line\tgerman_print\tdigitue\n'+'\n'.join(diff)+'\n')
    print(len(diff),'different lines')


if __name__ == '__main__':
    models = {n:RecognitionTaskModel.load_model(f'models/{n}_best.mlmodel') for n in ('german_print','digitue')}
    for stem,zones in PAGES.items():
        run(stem,zones,models)
