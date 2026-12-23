"""Capture py-reform UVDoc's inverse grid before resampling the enhanced scan."""
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from kraken_pages import PAGES, root

out = Path('tmp/geometry')
sys.path.insert(0,str(out/'reform'))
from py_reform.models import uvdoc_model as uv


def main():
    model = uv.UVDocModel(device='cpu',model_path=out/'best_model.pkl')
    for p,stem in enumerate(PAGES,1):
        im = Image.open(root/f'{stem}-levels.png').convert('L')
        start = perf_counter()
        # Stop at the grid so the same grayscale sampler can be used for both repos.
        def capture(warped_img,point_positions,img_size):
            x,y = point_positions[0].cpu().numpy()
            np.savez(out/f'uvdoc-{p}.npz', x=(x+1)*(im.width-1)/2, y=(y+1)*(im.height-1)/2)
            return warped_img[:,:,:1,:1]
        with patch.object(uv,'bilinear_unwarping',capture):
            model.process(im)
        print(p,perf_counter()-start)


if __name__=='__main__':
    main()
