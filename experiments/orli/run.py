"""Local-only ordered baseline screen. One image at a time, no OCR or polygons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from unittest.mock import patch

ROOT = Path('tmp/orli')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.update(HF_HUB_OFFLINE='1', HF_HOME=str(ROOT.resolve()/'hf'),
                  TORCH_HOME=str(ROOT.resolve()/'torch'), MPLCONFIGDIR=str(ROOT.resolve()/'mpl'))


def simple_page():
    """Independent sanity input: 20 horizontal lines with known baseline y."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('L',(1440,1920),255)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Times New Roman.ttf',46)
    for i in range(20):
        draw.text((110,180+80*i), f'{i+1}. The village lies beside a river in a quiet green valley.',
                  font=font, fill=0, anchor='ls')
    return im


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu','mps'], default='cpu')
    parser.add_argument('--limit', type=int, default=768)
    parser.add_argument('pages', nargs='*', default=['09','10','20'])
    args = parser.parse_args()
    device = args.device
    path = ROOT/'orli_base.safetensors'
    if not path.exists():
        raise SystemExit('Need verified weights: run experiments/orli/setup.sh model')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != 'a9a6b0caf497203e758dbd4fc624af10':
            raise SystemExit('Bad MD5')
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(0.20)
    from PIL import Image
    from kraken.models import load_models
    from orli.configs import OrliSegmentationInferenceConfig
    from safetensors import safe_open
    import timm

    torch.manual_seed(42)
    config = OrliSegmentationInferenceConfig(accelerator=device, device=1, batch_size=1,
                                            precision='bf16-mixed', polygonize=False,
                                            max_predicted_lines=args.limit)
    t = perf_counter()
    # Orli requests unrelated ImageNet initialization even when restoring a full model.
    create = timm.create_model
    with patch.object(timm, 'create_model', lambda *a, **kw: create(*a, **{**kw,'pretrained':False})):
        model, = load_models(str(path), tasks=['segmentation'])
    with safe_open(path, framework='pt') as ckpt:
        uid, = json.loads(ckpt.metadata()['kraken_meta'])
        # FusionLayer remaps internal .layer. names in the serialized state dict.
        for name, param in model.state_dict().items():
            if not torch.equal(param.detach(), ckpt.get_tensor(f'{uid}.{name}')):
                raise RuntimeError(f'Checkpoint mismatch: {name}')
    if list(model.user_metadata['image_size']) != [1920,1440]:
        raise ValueError('Unexpected model size')
    model.prepare_for_inference(config)
    print('torch', torch.__version__, device, 'load/prepare seconds', perf_counter()-t, flush=True)
    if args.limit < 768:
        seen = set()
        def trace(module, inputs, output):
            kind = type(module).__name__
            if kind not in seen:
                print(kind, 'input', inputs[0].dtype, 'output', output.dtype, flush=True)
                seen.add(kind)
        for module in model.nn.modules():
            if type(module).__name__ in ('Conv2d', 'MultiHeadAttention'):
                module.register_forward_hook(trace)
    for page in args.pages:
        suffix = '' if args.limit == 768 else f'-cap{args.limit}'
        dest = ROOT/f'{device}-{page}{suffix}.json'
        if dest.exists():
            raise FileExistsError(dest)
        src = Path('tmp/phase-m')/f'page{page}'/'scan.jpg'
        # Bypass Kraken task-level order postprocessing; retain native decoder order.
        with (simple_page() if page == 'simple' else Image.open(src)) as im, torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            im.load()
            if args.limit < 768:
                with model._fabric.init_tensor():
                    x = model.im_transforms(im)
                    rgb = model.im_transforms(im.convert('RGB'))
                print(im.mode, x.shape, x.dtype, x.device, 'vs RGB max difference', (x-rgb).abs().max().item(),
                      'autocast', torch.is_autocast_enabled(device), torch.get_autocast_dtype(device), flush=True)
                del x, rgb
            if (torch.ones(2,2,device=device) @ torch.ones(2,2,device=device)).dtype != torch.bfloat16:
                raise RuntimeError('No BF16 autocast')
            if device == 'mps':
                torch.mps.synchronize()
            t = perf_counter()
            pred = model.predict(im)
            if device == 'mps':
                torch.mps.synchronize()
            elapsed = perf_counter()-t
            stats = dict(size=im.size, device=device, seconds=elapsed, n=len(pred.lines),
                         eos=bool(model._last_eos_reached.item()),
                         peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
            print(page, stats, flush=True)
            dest.write_text(json.dumps(dict(**stats, lines=[l.baseline for l in pred.lines])))


if __name__ == '__main__':
    main()
