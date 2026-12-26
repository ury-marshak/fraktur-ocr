"""Pairwise direction probe on L3 unit masks, not a full Eynollah PAGE run."""
from collections import Counter, defaultdict
import json
import cv2
import numpy as np
from .compare import OUT
from fraktur_ocr.layout.masks import runtime


def main():
    ort = runtime()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    net = ort.InferenceSession(str(OUT/'order.onnx'),opts,providers=['CPUExecutionProvider'])
    inp, = net.get_inputs()
    print(inp.name, inp.shape, [(v.name, v.shape) for v in net.get_outputs()], flush=True)
    _,h,w,c = inp.shape
    if c != 3:
        raise ValueError('Expected NHWC')
    result = []
    for f in sorted(OUT.parent.glob('phase-m/page*/reading.json')):
        page = json.loads(f.read_text())
        pairs = [(e['left'],e['right']) for p in page['passages'] for e in p['seams'] if e['cross']]
        if not pairs:
            continue
        rows = page['rows']
        masks = defaultdict(lambda:np.zeros((h,w),np.float32))
        factor = np.array([w/page['width'], h/page['height']]*2)
        for row in rows.values():
            l,t,r,b = row['box']*factor
            masks[row['unit']][int(t):int(np.ceil(b)),int(l):int(np.ceil(r))] = 1
        layout = np.maximum.reduce(list(masks.values()))/5
        def before(i,j):
            a,b = [masks[rows[str(k)]['unit']] for k in (i,j)]
            sample = np.stack([a/3,layout,b/3],axis=-1)
            return float(net.run(None,{inp.name:sample[None]})[0][0,0])
        for i,j in pairs:
            forward, backward = before(i,j), before(j,i)
            state = 'agrees' if forward>=.5>backward else 'opposes' if backward>=.5>forward else 'inconsistent'
            result.append(dict(page=f.parent.name,left=i,right=j,forward=forward,reverse=backward,state=state))
            print(f.parent.name,i,j,round(forward,3),round(backward,3),state,flush=True)
    (OUT/'order.json').write_text(json.dumps(result,indent=2))
    print(Counter(r['state'] for r in result))


if __name__=='__main__':
    main()
