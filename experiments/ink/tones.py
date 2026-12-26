"""M3.5: full-page grayscale treatments. Ink fraction 1 means black, not white."""
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

OUT = Path('tmp/ink')
NAMES = {'A0':'Original', 'A1':'Existing OCR', 'A2':'Page levels', 'A3':'Paper normalization',
         'A4':'Global S', 'A5':'Binary 1×', 'A6':'Coverage 2×', 'A7':'Guided 2×',
         'A8':'Gentler paper', 'A9':'50% mask blend', 'A10':'Local threshold S',
         'A11':'Hybrid', 'A12':'Guided on levels', 'A13':'Guided on existing OCR',
         'A14':'Half strength', 'A15':'Guided 1×', 'A16':'Guided 4×',
         'A17':'Early ink · soft', 'A18':'Early ink · black'}


def parent():
    src = Path(os.environ.get('HISTORICAL_PAGES','../historical-pages')).resolve()/'src'
    if str(src) not in sys.path:
        sys.path.insert(0,str(src))
    import pulp_paper
    return pulp_paper


def coverage(high, scale):
    h,w = high.shape
    if h%scale or w%scale:
        raise ValueError('Mask does not divide evenly')
    # Integer subpixel counts, no intermediate 8-bit rounding.
    return high.reshape(h//scale,scale,w//scale,scale).mean((1,3),dtype=np.float32)/255


def mask(gray, scale=2):
    paper = parent()
    if scale==2:
        return np.asarray(paper.text_mask(gray))
    im = gray if scale==1 else gray.resize((gray.width*scale, gray.height*scale), Image.Resampling.LANCZOS)
    return np.asarray(paper.sauvola_mask(im,50*scale+1,.15))


def threshold(gray):
    """Sauvola at native scale, population variance, clipped neighborhoods."""
    def box(a):
        return cv2.boxFilter(a,cv2.CV_32F,(51,51),normalize=False,borderType=cv2.BORDER_CONSTANT)
    count=box(np.ones_like(gray,dtype='B'))
    x=gray.astype('f')
    mean=box(x)/count
    std=np.sqrt(np.maximum(0,box(x*x)/count-mean*mean))
    return mean*(1+.15*(std/128-1))


def byte(x):
    return np.rint(np.clip(x,0,1)*255).astype('B')


def guide(gray, m, ink=1., paper=1.):
    x=gray.astype('f')/255
    direction=1-2*m
    return byte(x+x*(1-x)*np.where(direction>0,paper*direction,ink*direction))


def early_ink(gray, m, black=False):
    """Neutral at 1/8. Ink weight rises from 0 at 1/8 to 1 at full coverage."""
    x=gray.astype('f')/255
    lift=np.maximum(1-8*m,0)
    weight=np.maximum((8*m-1)/7,0)
    return byte(x+lift*x*(1-x)-weight*x*(1 if black else 1-x))


def variants(raw, existing, four=False, early_only=False):
    for name, image in _variants(raw, existing, four, early_only):
        if not early_only or name in ('A17', 'A18'):
            yield name, image


def _variants(raw, existing, four, early_only):
    paper=parent()
    im=Image.fromarray(raw)
    yield 'A0',raw
    yield 'A1',existing
    levels=paper.artwork_levels(im,{})
    yield 'A2',np.asarray(levels)
    holes=paper.preliminary_holes(im,Image.new('L',im.size))
    plate=paper.plate(im.convert('RGB'),holes)
    if plate is None:
        raise ValueError('No illumination donors')
    normalized=paper.normalize(im,plate)
    del holes,plate
    gray=np.asarray(normalized)
    yield 'A3',gray
    x=gray.astype('f')/255
    yield 'A4',byte(x*x/(x*x+(1-x)**2))
    native=mask(normalized,1)
    yield 'A5',255-native
    high=mask(normalized)
    yield 'high',255-high
    m=coverage(high,2)
    del high
    yield 'A6',byte(1-m)
    yield 'A17',early_ink(gray,m)
    yield 'A18',early_ink(gray,m,black=True)
    if early_only:return
    yield 'A7',guide(gray,m)
    yield 'A8',guide(gray,m,paper=.5)
    yield 'A9',byte((x+1-m)*.5)
    t=threshold(gray)
    yield 'threshold',np.rint(t).astype('B')
    local=np.tanh((gray-t)/32)
    yield 'A10',byte(x+x*(1-x)*local)
    yield 'A11',byte(x+x*(1-x)*.5*(local+1-2*m))
    del t,local,x
    yield 'A12',guide(np.asarray(levels),coverage(mask(levels),2))
    yield 'A13',guide(existing,coverage(mask(Image.fromarray(existing)),2))
    yield 'A14',guide(gray,m,.5,.5)
    yield 'A15',guide(gray,native.astype('f')/255)
    if four:
        yield 'A16',guide(gray,coverage(mask(normalized,4),4))
