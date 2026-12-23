"""Resumable retrieval of the three Eynollah recognition checkpoints."""
import zipfile,subprocess,hashlib,json,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
base=Path('tmp/expC');parts=base/'parts';parts.mkdir(exist_ok=True,parents=True)
entry=next(f for f in json.load(open('tmp/line-search/zen.json'))['files'] if f['key'].startswith('models_inference_ocr'))
size=entry['size'];url=entry['links']['self'];step=1048576

def get(i):
    end=min(i+step,size);p=parts/str(i)
    if not p.exists() or p.stat().st_size!=end-i:
        for trial in range(5):
            res=subprocess.run(['curl','-fsSL','--max-time','110','-r',f'{i}-{end-1}',url,'-o',str(p)])
            if not res.returncode and p.stat().st_size==end-i:break
        else:raise RuntimeError(i)
    return i

if __name__=='__main__':
    if not (base/'end.zip').exists():
        subprocess.run(['curl','-fsSL','--retry','4','-r',f'{size-65536}-{size-1}',url,'-o',str(base/'end.zip')],check=True)
    assert (base/'end.zip').stat().st_size==65536
    dest=base/'ocr.zip';entries=zipfile.ZipFile(base/'end.zip').infolist()
    starts={z.filename:z.header_offset+size-65536 for z in entries}
    allparts=list(range(0,size,step));need={}
    for z in entries:
        if z.is_dir():continue
        start=starts[z.filename];need[z.filename]=set(range(start//step*step,min(size,start+z.compress_size+512),step))
    first=set().union(*(v for k,v in need.items() if 'trocr' not in k))|{allparts[-1]}
    with open(dest,'w+b') as out,ThreadPoolExecutor(32) as pool:
        out.truncate(size);out.seek(size-65536);out.write((base/'end.zip').read_bytes());out.flush()
        futures=[pool.submit(get,i) for i in sorted(allparts,key=lambda i:(i not in first,i))]
        for n,f in enumerate(as_completed(futures),1):
            i=f.result();out.seek(i);out.write((parts/str(i)).read_bytes());out.flush()
            if n%50==0:print(n,len(allparts),flush=True)
            for k in list(need):
                need[k].discard(i)
                if need[k]:continue
                with zipfile.ZipFile(dest) as z:z.extract(k,'models')
                del need[k];print('CRC verified',k,flush=True)
    with dest.open('rb') as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==entry['checksum']
    print('Archive verified')
