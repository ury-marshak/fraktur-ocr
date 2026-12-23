"""Extract only the Eynollah ONNX textline member from its Zenodo layout ZIP."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import zlib

URL = 'https://zenodo.org/api/records/21381102/files/models_inference_layout_v0_9_1.zip/content'
START, END = 138467288, 278663874  # local header through compressed payload
CACHE = Path('tmp/line-search')


def fetch(i):
    first = START + i*8762287
    end = min(first+8762287, END)
    path = CACHE/'chunks'/str(i)
    if path.exists() and path.stat().st_size == end-first:
        return path.read_bytes()
    pieces = []
    for j, a in enumerate(range(first,end,1300000)):
        b = min(a+1300000,end)
        piece = CACHE/'parts'/f'{i}.{j}'
        if not piece.exists() or piece.stat().st_size != b-a:
            req = Request(URL, headers={'Range':f'bytes={a}-{b-1}'})
            with urlopen(req,timeout=120) as response:
                if response.status != 206 or response.headers['Content-Range'] != f'bytes {a}-{b-1}/1847700967':
                    raise ValueError('Expected the pinned ZIP range')
                data = response.read()
                assert len(data)==b-a
                piece.write_bytes(data)
        pieces.append(piece.read_bytes())
    return b''.join(pieces)


if __name__ == '__main__':
    (CACHE/'parts').mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        payload = b''.join(pool.map(fetch,range(16)))
    assert payload[30:86] == b'models_eynollah/modelens_textline_0_1__2_4_16092024.onnx'
    model = zlib.decompress(payload[114:],-15)
    assert len(model)==149735395 and zlib.crc32(model)==3090675191
    print(hashlib.sha256(model).hexdigest())
    Path('models').mkdir(exist_ok=True)
    Path('models/eynollah-textline.onnx').write_bytes(model)
