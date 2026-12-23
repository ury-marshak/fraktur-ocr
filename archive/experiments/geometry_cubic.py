"""Run lmmx/page-dewarp through the page fit, retaining its pre-threshold grid."""
from pathlib import Path
import sys
import numpy as np
from time import perf_counter

out=Path('tmp/geometry')
sys.path.insert(0,str(out/'page-dewarp/src'))
from page_dewarp.image import WarpedImage
from page_dewarp.dewarp import norm2pix, project_xy


class Grid(WarpedImage):
    def threshold(self,page_dims,params):
        x,y=np.meshgrid(np.linspace(0,page_dims[0],161),np.linspace(0,page_dims[1],201))
        src=project_xy(np.c_[x.ravel(),y.ravel()].astype('f'),params)
        coords=norm2pix(self.cv2_img.shape,src,False).reshape(*x.shape,2).astype('f')
        self.grid=coords


if __name__=='__main__':
    for p,stem in enumerate(['annoshow-plus','annoshow-plus (1)'],1):
        start=perf_counter()
        obj=Grid(Path('tmp/kraken')/f'{stem}-levels.png')
        g=obj.grid
        assert np.isfinite(g).all()
        np.savez(out/f'cubic-{p}.npz',x=g[:,:,0],y=g[:,:,1])
        print(p,perf_counter()-start,g[::200,::160])
