from pathlib import Path
import csv,json,re
from rapidfuzz.distance.Levenshtein import distance
from fraktur_ocr.review import normalize
from .tones import OUT,NAMES

MODELS=['GP','EY','B24','B25']
ARMS={**NAMES,'B0':'Per-line levels'}
BASELINES={'GP':'A1','EY':'A0','B24':'B0','B25':'B0'}


def read(path):return json.loads(path.read_text())


def write(name,rows):
    if not rows:return
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t')
        writer.writeheader();writer.writerows(rows)


def projection(text,kind):
    if kind=='word':return text.split()
    if kind=='digit':return re.findall(r'\d+',text)
    if kind=='num':return re.findall(r'\d+(?:[.,]\d+)?|\b[IVXLCDM]+\b|[¼½¾]',text)
    if kind=='punct':return ''.join(re.findall(r'[^\w\s]',text))
    return text


def summarize(dataset):
    root=OUT/dataset
    stress=dataset=='stress'
    refs=read(Path('tmp/expC/reference.json')) if not stress else {k:dict(text=v,kind='digit') for k,v in read(root/'targets.json').items()}
    for r in refs.values():r['text']=normalize(r['text'])
    output={a:read(root/(a+'.json')) for a in ARMS if (root/(a+'.json')).exists()}
    summary=[]
    for a,preds in output.items():
        if a!='A16': assert set(refs)==set(preds)
        for model in MODELS:
            def errors(key,arm=a,kind='char'):
                return distance(projection(refs[key]['text'],kind),projection(output[arm][key][model],kind))
            kind='digit' if stress else 'char'
            err={k:errors(k,kind=kind) for k in preds}
            def compare(b):
                if b not in output:return None,None
                diff=[v-errors(k,b,kind) for k,v in err.items()]
                return sum(d<0 for d in diff),sum(d>0 for d in diff)
            good,bad=compare(BASELINES[model])
            base={'A12':'A2','A13':'A1'}.get(a,'A3')
            plus,minus=compare(base)
            row=dict(arm=a,model=model,lines=len(preds),edits=sum(err.values()),exact=sum(v==0 for v in err.values()),better=good,worse=bad,
                     control=base,improved=plus,regressed=minus)
            if not stress:
                row.update(chars=sum(len(refs[k]['text']) for k in preds),words=sum(len(refs[k]['text'].split()) for k in preds),
                           caption=sum(v for k,v in err.items() if refs[k]['kind']=='cap'),
                           initial=sum(v for k,v in err.items() if refs[k]['dataset']=='initial'),
                           **{metric:sum(errors(k,kind=metric) for k in preds) for metric in ('word','num','punct')},
                           conflicts=sum(l['GP']!=l['EY'] for l in preds.values()))
            summary.append(row)
    write(dataset+'.tsv',summary)
    print(dataset, 'GP EY B24 B25', 'digit exact' if stress else 'edits')
    for a in output:print(a,*[r['exact' if stress else 'edits'] for r in summary if r['arm']==a])
    return refs,output,summary


if __name__=='__main__':
    for name in ['refs','stress']:
        if (OUT/name/'A0.json').exists():summarize(name)
    write('layout.tsv',[read(p)['stats'] for p in sorted(OUT.glob('layout-*.json'))])
