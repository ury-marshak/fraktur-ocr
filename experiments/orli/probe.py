"""Operator smoke only: partial F32 weight + synthetic inputs; no page inference."""
import json
import sys
from pathlib import Path

import torch
from orli.modules import MultiHeadAttention

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
root = Path('tmp/orli')
path = root/'orli_base.safetensors'
with (path if path.exists() else root/'model.part').open('rb') as f:
    meta = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    info, = [v for k, v in meta.items() if k.endswith('.adapter.downsample_convs.0.conv.weight')]
    assert info == {'shape':[256,256,3,3], 'data_offsets':[0,2359296], 'dtype':'F32'}
    w = torch.frombuffer(bytearray(f.read(2359296)), dtype=torch.float32).reshape(info['shape'])

print(torch.__version__)
for device in sys.argv[1:] or ['cpu', 'mps']:
    torch.manual_seed(123)
    layer = MultiHeadAttention(embed_dim=576, num_heads=9, num_kv_heads=9, head_dim=64,
                               **{k+'_proj':torch.nn.Linear(576,576) for k in ['q','k','v','output']})
    layer.setup_cache(1, torch.float32, 4)
    layer.to(device).eval()
    x = torch.randn(1,1,576,device=device)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        conv = torch.nn.functional.conv2d(torch.randn(1,256,12,12,device=device), w.to(device), stride=2, padding=1)
        for i in (1,2):
            attn = layer(x,x,mask=(torch.arange(4,device=device)<i)[None,None])
        for y in (conv, attn):
            print(device, list(y.shape), y.dtype, y.float().norm().item())
            assert y.dtype == torch.bfloat16 and y.isfinite().all()
