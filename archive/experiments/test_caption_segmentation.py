"""Controlled small-region deskew experiment. No OCR or reference-driven crop selection."""
import csv
from rapidfuzz.distance import Levenshtein
from ocr_page06 import zones,Image,Path,json,mx,net,RecognitionTaskModel,estimate,warp,layout,Segmentation,run,config
from benchmark_resolution import norm


def main():
    base=Path('tmp/page06');out=base/'segmentation';out.mkdir(exist_ok=True)
    raw=Image.open(base/'page06-levels.png').convert('L')
    mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engine=net.GermanPrint.load('models/german_print_fp16.safetensors')
    refs=dict(csv.reader(open('page06-captions.tsv'),delimiter='\t'))
    prior={r['id']:r['text'] for r in json.loads((base/'page06.json').read_text())['lines']}
    params=estimate(raw,zones,6,min_height=60)
    im,_=warp(raw,6,'auto',params,zones)
    lines=list(layout(im,zones,min_spacing=6.0))
    assert [l.id for l in lines]==list(prior)
    def ratio(i):
        x,y,r,b=lines[i].bbox;return (r-x)/(b-y)
    order=sorted(range(len(lines)),key=ratio)
    seg=Segmentation(type='bbox',imagename='page06',text_direction='horizontal-lr',script_detection=False,lines=[lines[i] for i in order])
    pred=run('resize',(im,seg,order),model,config(model,'cpu',96),engine,allow_blank=True)[0]
    after=dict(zip(prior,pred,strict=True))
    print('body changes',sum(prior[k]!=after[k] for k in prior if k not in refs))
    with (out/'captions.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['id','reference','before','after','edits_before','edits_after'])
        for k,ref in refs.items():
            e=[Levenshtein.distance(norm(d[k]),norm(ref)) for d in [prior,after]]
            if prior[k]!=after[k]: print(k,e,prior[k],'=>',after[k])
            w.writerow([k,ref,prior[k],after[k],*e])
    print('total edits',*[sum(Levenshtein.distance(norm(d[k]),norm(ref)) for k,ref in refs.items()) for d in [prior,after]])
    for l in lines:
        if l.id.startswith('cap76'):
            print(l.id,l.bbox); im.crop(l.bbox).save(out/f'{l.id}.png')
    im.crop((1430,2095,2480,2225)).save(out/'corrected.png')
    (out/'params.json').write_text(json.dumps(params,indent=2))


if __name__=='__main__':main()
