"""Pinned serialized modules, no auto-installs, hub clients or unrestricted pickle."""
from hashlib import sha256
import io
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.block import PSABlock, C2PSA, SPPF, Attention, Bottleneck, C3k2, C3k
from ultralytics.nn.modules.conv import Conv, DWConv, Concat
from ultralytics.nn.modules.head import Detect
import cv2

cv2.setNumThreads(2)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
OUT = Path('tmp/cuttlefisher')
FILES = {'best.pt':'4285ba37b1a7e8554530a97ef06656bcc93aa9a7e3b18994bf6b5cbf55685d36',
         'phase2_best.pt':'dc7f9768d7859f05d8c4bfafe776499ae87595afcf69b9dfccbfdab9f7940235'}
ALLOWED = [DetectionModel, DWConv, PSABlock, C2PSA, SPPF, Attention, Bottleneck,
           C3k2, Concat, Detect, Conv, C3k, nn.Upsample, nn.ModuleList, nn.SiLU,
           nn.Sequential, nn.MaxPool2d, nn.Conv2d, nn.BatchNorm2d, nn.Identity]


def load(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FILES[path.name]:
        raise ValueError('checkpoint digest mismatch')
    with torch.serialization.safe_globals(ALLOWED):
        if torch.serialization.get_unsafe_globals_in_checkpoint(io.BytesIO(raw)):
            raise ValueError('unexpected globals')
        data = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    model = data['model'].float().eval()
    head = model.model[-1]
    print(type(model),head.end2end,head._modules.keys(),head.__dict__.get('end2end'), head.__dict__.get('_end2end'))
    assert type(model) is DetectionModel and not head.end2end
    head.max_det = 600
    print(path, data.get('version'), data.get('license'), model.names, flush=True)
    return model


@torch.inference_mode()
def run(phase, path, e2e):
    from ultralytics.utils.nms import non_max_suppression
    start = perf_counter()
    model = load(path)
    model.model[-1].end2end = e2e
    print('load', perf_counter()-start)
    pages = {}
    for n in '03 09 10 19 20 21'.split():
        start = perf_counter()
        image = cv2.imread(f'tmp/phase-m/page{n}/scan.jpg', cv2.IMREAD_COLOR)
        h,w = image.shape[:2]
        gain = 1280/max(h,w)
        u,v = round(w*gain), round(h*gain)
        dx,dy = (-u)%32, (-v)%32
        x,y = dx//2, dy//2
        resized = cv2.resize(image,(u,v))
        del image
        frame = cv2.copyMakeBorder(resized,y,dy-y,x,dx-x,cv2.BORDER_CONSTANT,value=(114,114,114))
        inp = torch.from_numpy(frame[:,:,::-1].transpose(2,0,1).copy()).float().div_(255)[None]
        t = perf_counter()
        raw = model(inp)[0]
        pred = raw[0] if e2e else non_max_suppression(raw,.1,.7,max_det=600)[0]
        assert pred.shape[1] == 6
        elapsed = perf_counter()-t
        boxes = []
        for l,a,r,b,score,c in pred.tolist():
            if score < .1:
                continue
            box = [max(0,(l-x)/gain),max(0,(a-y)/gain),min(w,(r-x)/gain),min(h,(b-y)/gain)]
            boxes.append(dict(label=model.names[int(c)], score=score, bbox=box))
        total = perf_counter()-start
        print(phase,n,w,h,len(boxes),elapsed,total,flush=True)
        pages[n] = dict(width=w,height=h,seconds=total,forward=elapsed,regions=boxes)
        (OUT/f'p{phase}.json').write_text(json.dumps(pages,indent=1))


if __name__ == '__main__':
    for e2e in (False, True):
        for phase,name in enumerate(FILES,1):
            run(str(phase)+('e' if e2e else ''),OUT/name,e2e)
