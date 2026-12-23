"""Fetch the default Eynollah binarizer from the pinned inference extra ZIP."""
import hashlib,subprocess,struct,zipfile,zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path('tmp/binphase');parts=base/'parts';parts.mkdir(exist_ok=True,parents=True)
url='https://zenodo.org/api/records/21381102/files/models_inference_extra_v0_9_1.zip/content'
size=690495057

def get(a,b):
    p=parts/str(a)
    if not p.exists() or p.stat().st_size!=b-a:
        subprocess.run(['curl','-fsSL','--retry','5','--max-time','105','-r',f'{a}-{b-1}',url,'-o',str(p)],check=True)
    data=p.read_bytes();assert len(data)==b-a;return data

if __name__=='__main__':
    end=base/'end.zip'
    if not end.exists():end.write_bytes(get(size-65536,size))
    z=zipfile.ZipFile(end).getinfo('models_eynollah/eynollah-binarization_20210425.onnx')
    start=z.header_offset+size-65536;stop=start+z.compress_size+512;step=1048576
    with ThreadPoolExecutor(28) as pool:
        payload=b''.join(pool.map(lambda i:get(i,min(i+step,stop)),range(start,stop,step)))
    n,m=struct.unpack_from('<HH',payload,26);pos=30+n+m
    assert payload[30:30+n].decode()==z.filename
    data=zlib.decompress(payload[pos:pos+z.compress_size],-15)
    assert len(data)==z.file_size and zlib.crc32(data)==z.CRC
    print(hashlib.sha256(data).hexdigest());Path('models/eynollah-binarization_20210425.onnx').write_bytes(data)
