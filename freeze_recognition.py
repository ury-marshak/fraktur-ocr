"""Recreate B3's actual masked/deskewed inputs and attach references separately."""
import csv,json,hashlib
from pathlib import Path
import cv2
from benchmark_layout import components,crop,root
from heldout_regions import boxes

out=Path('tmp/expC');dest=out/'crops';dest.mkdir(exist_ok=True)
manifest=[];refs={};prior={}
for p in (1,2,6):
    folder=Path(f'tmp/lines/joined-{p}')
    for row in json.loads((folder/'results.json').read_text())['rows']:
        if row['ref'] is None:continue
        key=row['id'];path=folder/f'{key}.png'
        manifest.append(dict(id=key,path=str(path),page=str(p)))
        refs[key]=dict(text=row['ref'],kind='cap' if row['zone'].startswith('cap') else 'body',dataset='initial')
        prior[key]=row['text']
assert len(refs)==92
manual={(int(y),k):s.split('|') for y,k,s in csv.reader(open('heldout-reference.tsv'),delimiter='\t')}
for f in sorted(Path('tmp/heldout').glob('*-levels.png')):
    year=int(f.name[:4]);folder=root/str(year);gray=cv2.imread(str(f),0);s=gray.shape[1]/700
    cc,stats,lines=components(cv2.imread(str(folder/'lines.png'),0),cv2.imread(str(root/'B3'/f'{year}.png'),-1))
    previous=json.loads((folder/'B3.json').read_text());items=[]
    for rid,g in lines:
        c=crop(gray,cc,stats,g)
        if c is None:continue
        box,img=c;i=len(items);assert previous[i]['box']==list(box) and previous[i]['region']==rid
        key=f'{year}_{i:03}';path=dest/f'{key}.png';img.save(path)
        prior[key]=previous[i]['text'];items.append((key,box))
        manifest.append(dict(id=key,path=str(path),page=str(year)))
    assert len(items)==len(previous)
    for kind,rect in zip(('body','cap'),boxes[year]):
        l,t,u,v=[a*s for a in rect]
        matched=[key for key,(x,y,b,c) in items if t<=(y+c)/2<v and min(u,b)-max(l,x)>=.5*min(b-x,u-l)]
        for key,text in zip(matched,manual[year,kind],strict=True):
            assert key not in refs
            refs[key]=dict(text=text,kind=kind,dataset='heldout')
manifest.sort(key=lambda item:item['id'] not in refs)
assert len(refs)==190 and len(manifest)==len(prior)==2271
for item in manifest:item['sha256']=hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
for name,obj in [('reference',refs),('prior',prior),('manifest',manifest)]:
    (out/f'{name}.json').write_text(json.dumps(obj,ensure_ascii=False,indent=1))
