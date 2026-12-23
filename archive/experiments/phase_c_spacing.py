"""Post-hoc diagnostic only: assess digit–em dash–digit spacing; keep raw OCR."""
import csv,re
from pathlib import Path
from rapidfuzz.distance import Levenshtein as lev
root=Path('tmp/phaseC')
rows=list(csv.DictReader((root/'lines.tsv').open(),delimiter='\t'))
def norm(t):
    t=' '.join(t.replace('ſ','s').replace('⸗','-').replace('--','—').split())
    return re.sub(r'(?<=\d) +(?=[¼½¾])','',t)
with (root/'spacing.tsv').open('w',newline='') as f:
    w=csv.writer(f,delimiter='\t');w.writerow(['model','id','dataset','baseline','after','reference','raw','candidate'])
    for m in ('Nearest','German Print MLX'):
        for r in rows:
            x,y=norm(r['text']),norm(r[m]);candidate=re.sub(r'(?<=\d) *— *(?=\d)','—',r[m]);z=norm(candidate)
            assert lev.distance(x,y)==int(r[m+'_edits'])
            w.writerow([m,r['id'],r['dataset'],lev.distance(x,y),lev.distance(x,z),r['text'],r[m],candidate])
