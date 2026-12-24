"""New landscape-only development patterns; never modify the original split."""
import csv,json,re,shutil,sys
from pathlib import Path
from PIL import Image
from h_run import ROOT,load,window,sha
from h_strips import WIDTHS,axis
from fraktur_ocr.enhance import enhance

OUT=ROOT/'more'


def scan():
    old={r['source'] for r in csv.DictReader(open('tmp/corpus60/manifest.tsv'),delimiter='\t')}
    rows=[]
    for path in sorted(Path('/Users/ury/work/load-wasche/data').rglob('*')):
        if path.suffix.lower() not in ('.jpg','.jpeg','.tif','.tiff','.png') or str(path) in old:continue
        try:
            with Image.open(path) as im:w,h=im.size
        except OSError:continue
        if w>h:rows.append((w,h,str(path)))
    with (OUT/'landscape.tsv').open('w') as f:csv.writer(f,delimiter='\t').writerows(rows)


def run():
    pages={};paths=list(csv.reader((OUT/'landscape.tsv').open(),delimiter='\t'))
    for i in (69,1,42,315):
        w,h,src=paths[i];key=re.search(r'\d{4}-\d\d ',src)[0].strip()+'_'+Path(src).stem
        assert key in ('1913-02_page20','1897-01_page12','1898-10_page14','1919-06_page18')
        dest=OUT/(key+'.jpg');shutil.copyfile(src,dest);assert sha(src if isinstance(src,Path) else Path(src))==sha(dest)
        pages[key]=dict(source=src,size=[int(w),int(h)],sha256=sha(dest))
    (OUT/'pages.json').write_text(json.dumps(pages,indent=2,ensure_ascii=False))
    predict,_=load('eynollah')
    for key,p in pages.items():
        w,h=p['size'];path=OUT/(key+'.json');data=json.loads(path.read_text()) if path.exists() else {}
        level=enhance(OUT/(key+'.jpg'),OUT);im=Image.open(level).convert('L')
        assert im.size==(w,h)
        for n,percentages in {1:[100],**WIDTHS}.items():
            for pct in percentages:
                for x,r in axis(w,n,pct/100):
                    k=f'{x}-{r}'
                    if k not in data:data[k]=window(predict,im,(x,0,r,h))
                tmp=path.with_suffix('.part');tmp.write_text(json.dumps(data));tmp.replace(path)
                print(key,n,pct,len(data),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if '--scan' in sys.argv:scan()
    else:run()
