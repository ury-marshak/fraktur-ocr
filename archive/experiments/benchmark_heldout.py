"""Fixed-region evaluation on 12 new issues. No reference-dependent selection."""
import csv,json
from statistics import mean
from unittest.mock import patch
from heldout_regions import boxes,source,out
from benchmark_lines import (mx,net,RecognitionTaskModel,config,estimate,warp,layout,
    segments,align,recognize,norm,Levenshtein)
from eynollah_lines import predict


def evaluate(year,model,cfg,engine):
    raw=source(year)
    folder=out/str(year);folder.mkdir(exist_ok=True)
    zones=[]
    for name,rect in zip(('body','cap'),boxes[year]):
        l,t,r,b=[a/.7 for a in rect]
        bands=[(l,r,b)]
        if year==1917 and name=='cap':bands=[(l,587/.7,245/.7),(l,r,b)]
        zones.append((name,t,*bands))
        raw.crop(tuple(round(a*raw.width/700) for a in rect)).save(folder/f'{name}.png')
    def deskew(height):return warp(raw,year,'auto',estimate(raw,zones,year,min_height=height),zones)[0]
    orig=deskew(180);im=deskew(60)
    old=list(layout(orig,zones,min_spacing=6));new=list(layout(im,zones,min_spacing=6))
    mask=predict(im,folder)
    arms={}
    for method in ['projection','deskew','ocropus','ccomps','eynollah','joined']:
        base=method=='projection'
        items=segments(orig if base else im,zones,old if base else new,method,mask)
        scores=[];original=model.predict
        def capture(*args,**kwargs):
            for pred in original(*args,**kwargs):
                scores.append(mean(map(float,pred.confidences)) if len(pred.confidences) else 0.)
                yield pred
        with patch.object(model,'predict',capture):
            texts=recognize(items,model,cfg,engine) if items else []
        order=sorted(range(len(items)),key=lambda i:items[i][1].width/items[i][1].height)
        conf=dict(zip(order,scores,strict=True))
        arms[method]={name:[] for name,*_ in zones}
        for i,((line,crop),s) in enumerate(zip(items,texts,strict=True)):
            arms[method][line.id.split('_')[0]].append((line,s,conf[i]))
    def match(a,b):return align([i[0] for i in a],[i[0] for i in b])
    for m in ('guarded','hybrid','confidence'):arms[m]={}
    for name,*_ in zones:
        old=arms['projection'][name];cc=arms['ccomps'][name];nn=arms['joined'][name]
        guard=cc if len(match(old,cc))==len(old)==len(cc) else old
        arms['guarded'][name]=guard
        primary,other=(guard,nn) if name=='body' else (nn,guard)
        arms['hybrid'][name]=primary
        pairs=match(primary,other)
        selected=list(primary)
        if len(pairs)==len(primary)==len(other):
            for i,j in pairs.items():
                if other[j][2]>primary[i][2]:selected[i]=other[j]
        arms['confidence'][name]=selected
    results={m:{k:[dict(box=l.bbox,text=t,confidence=c) for l,t,c in items] for k,items in groups.items()} for m,groups in arms.items()}
    (folder/'ocr.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(year,flush=True)


if __name__=='__main__':
    mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engine=net.GermanPrint.load('models/german_print_fp16.safetensors')
    for year in boxes:evaluate(year,model,config(model,'cpu',96),engine)
