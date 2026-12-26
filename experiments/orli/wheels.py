"""Optional IPv4 fallback on macOS: run from tmp/orli after uv pip compile (see README)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import subprocess


def fetch(item):
    name,version = item
    files = list(Path('cache/wheels-v8/pypi',name).glob(version+'-*.msgpack'))
    if len(files) != 1:
        raise ValueError((name,files))
    url, = re.findall(rb'https://files.pythonhosted.org/packages/[a-zA-Z0-9/_.+-]+?\.whl',files[0].read_bytes())
    file = Path('wheels',url.decode().split('/')[-1])
    if not file.exists():
        tmp = file.with_suffix('.part')
        subprocess.run(['curl','-4','-fsSL','--max-time','600','--retry','2','-C','-',url.decode(),'-o',str(tmp)],check=True)
    else:
        tmp = file
    with tmp.open('rb') as f:
        if 'sha256:'+hashlib.file_digest(f,'sha256').hexdigest() not in pins:
            raise ValueError(f'Unrecognized wheel: {file}')
    tmp.rename(file)
    print(file, flush=True)


if __name__ == '__main__':
    Path('wheels').mkdir(exist_ok=True)
    pins = Path('pins.txt').read_text()
    items = re.findall(r'^([\w.-]+)==([^ ]+)',pins,re.M)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch,sorted(items,key=lambda p:p[0] not in ['torch','pyarrow','scipy','timm'])))
