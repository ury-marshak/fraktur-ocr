"""Bonn semantic layout + baseline evidence only. Run at repository root."""
import hashlib
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

OUT = Path('tmp/bonn_layout')
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def checked(path, sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'Unexpected digest: {path}')
    return path


def weights(name, sha):
    return torch.load(checked(OUT/name, sha), weights_only=True, map_location='cpu')


def layout_model():
    # Pinned upstream architecture only. Remove unused training helper import.
    source = checked(OUT/'Chronicling-Germany-Code-master/src/cgprocess/layout_segmentation/models/dh_segment.py',
                     'fc19cbd4b28f9c9b1eecf0e79ece35dc22a4e2762dbc3d04d822093af71347bd')
    ns = {'__name__': 'dh_segment'}
    exec(source.read_text().replace('from cgprocess.layout_segmentation.utils import replace_substrings', ''), ns)
    model = ns['DhSegment']([3, 4, 6, 4], out_channel=10)
    # Buffers default to long upstream, which would truncate ImageNet floats.
    model.means = model.means.float()
    model.stds = model.stds.float()
    model.load_state_dict(weights('layout_2025-05-14.pt', '222f55cbdbbcebbd0fd1267dde87942d1271f5c8b4791fbbdb344d3e21164e6b'))
    return model.eval().to(memory_format=torch.channels_last)


def baseline_model():
    # MONAI BasicUNet defaults, expressed functionally on multiples of 16.
    d = weights('baseline_2025-05-19.pt', '49371af61edf6a78de30bf2697206377e4729b2bf8c501f09f7562812f229180')
    used = set()

    def params(name):
        keys = [name+'.weight', name+'.bias']
        used.update(keys)
        return tuple(d[k] for k in keys)

    def pair(x, name):
        for i in range(2):
            p = f'{name}.conv_{i}.'
            x = F.conv2d(x, *params(p+'conv'), padding=1)
            weight, bias = params(p+'adn.N')
            x = F.instance_norm(x, weight=weight, bias=bias)
            x = F.leaky_relu(x, .1)
        return x

    def predict(x):
        skips = [pair(x, 'conv_0')]
        for i in range(1, 5):
            skips.append(pair(F.max_pool2d(skips[-1], 2), f'down_{i}.convs'))
        x = skips.pop()
        for i in range(4, 0, -1):
            x = F.conv_transpose2d(x, *params(f'upcat_{i}.upsample.deconv'), stride=2)
            x = pair(torch.cat([skips.pop(), x], 1), f'upcat_{i}.convs')
        logits = F.conv2d(x, *params('final_conv'))
        assert used == set(d)
        return logits[:, 2:4].softmax(1)[:, 1] - logits[:, 4:].softmax(1)[:, 1]
    return predict


@torch.inference_mode()
def infer(im, model, layout):
    if not layout:
        im = im.resize(tuple(n//2 for n in im.size), Image.Resampling.BILINEAR)
    w, h = im.size
    out = np.zeros((h, w), dtype=np.uint8)
    core, halo = 768, 128
    for y in range(0, h, core):
        for x in range(0, w, core):
            a, b = min(core, w-x), min(core, h-y)
            right = x + (a+31)//32*32 + halo
            bottom = y + (b+31)//32*32 + halo
            crop = np.array(im.crop((x-halo, y-halo, right, bottom)))
            t = torch.from_numpy(crop).float()[None, None].expand(1, 3, -1, -1)/255
            z = model(t.contiguous(memory_format=torch.channels_last))
            z = z.max(1).indices if layout else (z.clamp(0, 1)*255).round()
            out[y:y+b, x:x+a] = z[0, halo:halo+b, halo:halo+a].byte().numpy()
    return Image.fromarray(out)


if __name__ == '__main__':
    models = {'base':baseline_model(), 'layout':layout_model()}
    for page in ('09', '10', '21', '19'):
        im = Image.open(f'tmp/phase-m/page{page}/scan.jpg').convert('L')
        for name, model in models.items():
            start = time.monotonic()
            target = OUT/f'{page}-{name}.png'
            if not target.exists():
                infer(im, model, name=='layout').save(target)
                print(target, round(time.monotonic()-start, 2), flush=True)
