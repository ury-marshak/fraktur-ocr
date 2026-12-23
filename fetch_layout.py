"""Retrieve pinned Eynollah model entries in resumable ZIP ranges."""
import subprocess, zlib, struct, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fetch_textline import URL

entries={'main':(803647869,943488447,149848856,2233417479),
         'full':(1471005812,1610215209,149626714,2574622035)}

def chunk(job):
    a,b=job
    p=Path('tmp/expB/parts')/str(a)
    if not p.exists() or p.stat().st_size!=b-a:
        subprocess.run(['curl','-fsSL','--retry','4','--max-time','180','-r',f'{a}-{b-1}',URL,'-o',str(p)],check=True)
    assert p.stat().st_size==b-a
    return p.read_bytes()

if __name__=='__main__':
    Path('tmp/expB/parts').mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(24) as pool:
        jobs={k:[pool.submit(chunk,(a,min(a+1048576,end))) for a in range(start,end,1048576)] for k,(start,end,*_) in entries.items()}
        for k,parts in jobs.items():
            payload=b''.join(p.result() for p in parts)
            n,m=struct.unpack_from('<HH',payload,26)
            data=zlib.decompress(payload[30+n+m:],-15)
            assert (len(data),zlib.crc32(data))==entries[k][2:]
            print(k,payload[30:30+n],hashlib.sha256(data).hexdigest(),flush=True)
            Path(f'models/eynollah-{k}.onnx').write_bytes(data)
