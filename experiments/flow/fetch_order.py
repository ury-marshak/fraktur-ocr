"""Fetch only the 20250824 reading-order ONNX member from pinned Eynollah layout release."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import struct
import zlib
from .compare import OUT
from weights.fetch_textline import URL

START, SIZE = 420804963, 99580545


def chunk(offset):
    end = min(offset + 1048576, SIZE+512)
    file = OUT/'chunks'/str(offset)
    if not file.exists() or file.stat().st_size != end-offset:
        subprocess.run(['curl','-fsSL','--max-time','40','--retry','2','--max-filesize','1048576',
                        '-r',f'{START+offset}-{START+end-1}',URL,'-o',str(file)],check=True)
    if file.stat().st_size != end-offset:
        raise ValueError('Wrong response size')
    return file.read_bytes()


if __name__ == '__main__':
    (OUT/'chunks').mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        raw = b''.join(pool.map(chunk,range(0,SIZE+512,1048576)))
    n,m = struct.unpack_from('<HH',raw,26)
    if raw[30:30+n] != b'models_eynollah/model_eynollah_reading_order_20250824.onnx':
        raise ValueError('Unexpected ZIP member')
    data = zlib.decompress(raw[30+n+m:30+n+m+SIZE],-15)
    if (len(data),zlib.crc32(data)) != (106813881,776211336):
        raise ValueError('Invalid model')
    (OUT/'order.onnx').write_bytes(data)
