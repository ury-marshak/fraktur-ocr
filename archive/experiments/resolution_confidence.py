"""Replay the resolution sweep and retain Kraken records' per-character CTC peaks."""
import csv,json,re
from statistics import mean
from unittest.mock import patch
from benchmark_resolution import (out,inputs,resize,net,bench,mx,config,RecognitionTaskModel,norm,Levenshtein)


def main():
    mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engine=net.GermanPrint.load('models/german_print_fp16.safetensors');cfg=config(model,'cpu',96)
    p6,anno,ids,refs,_=inputs()
    saved=list(csv.DictReader((out/'lines.tsv').open(),delimiter='\t'))
    assert ids==[r['id'] for r in saved]
    data={k:{} for k in ids}
    predict=model.predict
    for label in list(saved[0])[2:]:
        h,w=map(int,re.findall(r'\d+',label))
        def prepare(method,crops):return [resize(c,h,w) for c in crops]
        def capture(*args,**kwargs):
            for pred in predict(*args,**kwargs):
                scores.append(list(map(float,pred.confidences)))
                yield pred
        offset=0
        with patch.object(bench,'prepare',prepare),patch.object(model,'predict',capture):
            for page in (p6,anno):
                scores=[]
                text=bench.run('resize',page,model,cfg,engine,allow_blank=True)[0]
                for i,conf in zip(page[2],scores,strict=True):
                    key=ids[offset+i];t=text[i]
                    assert saved[offset+i][label]==t and len(conf)==len(t),(key,label,t)
                    data[key][label]=dict(text=t,mean=mean(conf) if conf else 0,minimum=min(conf,default=0),
                        edits=Levenshtein.distance(norm(refs[key]),norm(t)) if key in refs else None,scores=conf)
                offset+=len(text)
        print(label, data['cap76_2'][label]['mean'],flush=True)
    (out/'confidence.json').write_text(json.dumps(data,ensure_ascii=False))
    with (out/'confidence.tsv').open('w') as f:
        writer=csv.writer(f,delimiter='\t');writer.writerow(['id','setting','edits','mean','min','text','character_peaks'])
        for k,records in data.items():
            for label,r in records.items():
                writer.writerow([k,label,r['edits'],r['mean'],r['minimum'],r['text'],' '.join(f'{c}:{v:.4f}' for c,v in zip(r['text'].replace(' ','·'),r['scores']))])


if __name__=='__main__':main()
