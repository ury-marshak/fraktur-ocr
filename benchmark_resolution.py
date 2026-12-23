"""Sweep recognizer input sizes on fixed page06 and ANNO regional-deskew crops."""
import csv,json,re,sys
from pathlib import Path
from statistics import median
from unittest.mock import patch
from PIL import Image
from rapidfuzz.distance import Levenshtein
import mlx.core as mx
from kraken_pages import BBoxLine,Segmentation,RecognitionTaskModel
from benchmark_mlx import config
import benchmark_dewarp as bench
import mlx_german_print as net

base=Path('tmp/page06')
out=base/'resolution'

def norm(t):
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)


def page(im,lines):
    def ratio(i):
        x,y,r,b=lines[i].bbox
        return (r-x)/(b-y)
    order=sorted(range(len(lines)),key=ratio)
    seg=Segmentation(type='bbox',imagename='test',text_direction='horizontal-lr',script_detection=False,lines=[lines[i] for i in order])
    return im,seg,order


def inputs():
    rows=json.loads((base/'page06.json').read_text())['lines']
    lines=[BBoxLine(id=r['id'],bbox=tuple(r['bbox'])) for r in rows]
    p6=page(Image.open(base/'deskewed.png').convert('L'),lines)
    refs={r['region']:r['visual_reference'] for r in csv.DictReader((base/'comparison.tsv').open(),delimiter='\t') if r['visual_reference']}
    refs.update(csv.reader(open('page06-captions.tsv'),delimiter='\t'))
    ids=[r['id'] for r in rows];crops=[];prior=[]
    for p,i,text in csv.reader(open('kraken-reference.tsv'),delimiter='\t'):
        folder=Path(f'tmp/geometry/auto-{p}')
        crops.append(Image.open(folder/f'{i}.png').convert('L'))
        key=f'anno{p}_{i}';refs[key]=text;ids.append(key)
        prior.append(json.loads((folder/'german_print-resize.json').read_text())[int(i)])
    im=Image.new('L',(max(c.width for c in crops),sum(c.height for c in crops)),255)
    y=0;lines=[]
    for name,c in zip(ids[len(rows):],crops,strict=True):
        im.paste(c,(0,y));lines.append(BBoxLine(id=name,bbox=(0,y,c.width,y+c.height)));y+=c.height
    return p6,page(im,lines),ids,refs,[r['text'] for r in rows]+prior


def resize(c,h,percent):
    w=max(1,int(c.width*h*percent/(100*c.height)))
    img=c.resize((w,h),Image.Resampling.LANCZOS)
    if h<120:
        padded=Image.new('L',(w,120),255);padded.paste(img,(0,(120-h)//2));return padded
    return img


def main():
    out.mkdir(exist_ok=True)
    mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engine=net.GermanPrint.load('models/german_print_fp16.safetensors');cfg=config(model,'cpu',96)
    p6,anno,ids,refs,prior=inputs()
    groups={g:[k for k in refs if k.startswith(prefix)] for g,prefix in [('captions','cap'),('anno','anno')]}
    groups['body']=[k for k in refs if not k.startswith(('cap','anno'))]
    print({k:(len(v),sum(len(norm(refs[i])) for i in v)) for k,v in groups.items()},flush=True)
    runs=[(120,100)]+[(h,100) for h in (60,80,96,104,112,116,124,127)]+[(120,w) for w in (50,67,75,85,90,95,105,110,125,150)]
    results=[];predictions={}
    for h,w in runs:
        label=f'h{h}-w{w}'
        def prepare(method,crops):return [resize(c,h,w) for c in crops]
        with patch.object(bench,'prepare',prepare):
            def run(p):return bench.run('resize',p,model,cfg,engine,allow_blank=True)
            text,images,_=run(p6)
            times=[]
            for _ in range(3):
                repeat,_,timing=run(p6);assert text==repeat
                times.append(timing['total'])
            held=run(anno)[0]
        pred=dict(zip(ids,text+held,strict=True));predictions[label]=pred
        errors={k:sum(Levenshtein.distance(norm(pred[i]),norm(refs[i])) for i in v) for k,v in groups.items()}
        rec=dict(setting=label,**errors,total=sum(errors.values()),page06_s=round(median(times),4),blank=sum(not t.strip() for t in text),changed=sum(a!=b for a,b in zip(text,prior)),anno_changed=sum(a!=b for a,b in zip(held,prior[len(text):])),width=round(median(i.width for i in images)))
        print(rec,flush=True);results.append(rec)
        (out/'results.json').write_text(json.dumps(results,indent=2))
        with (out/'lines.tsv').open('w') as f:
            wr=csv.writer(f,delimiter='\t');wr.writerow(['id','reference',*predictions]);wr.writerows([k,refs.get(k,''),*[v[k] for v in predictions.values()]] for k in ids)


if __name__=='__main__':main()
