"""Batched MLX approximation of Kraken 7.3's CenterNormalizer for grayscale lines."""
from collections import defaultdict
from functools import lru_cache

import mlx.core as mx
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d


@lru_cache(maxsize=64)
def filters(h):
    def gaussian(sigma):
        r = int(4*sigma + .5)
        w = np.exp(-.5*(np.arange(-r,r+1)/sigma)**2)
        return w/w.sum()

    # Vertical filters are short enough to express as dense band matrices.
    delta = np.arange(h)[:,None]-np.arange(h)
    g = gaussian(h*.5)
    k = h//2
    uniform = ((-delta >= -(k//2)) & (-delta < k-k//2))/k
    # SciPy filters integer peaks into an integer output, sometimes truncating
    # a constant value by one. Calibrate once per height, not per line.
    flat = gaussian_filter1d(np.arange(h)[:,None], h*.3, axis=1)[:,0]
    return (mx.array(g[delta+len(g)//2], mx.float32),
            mx.array(gaussian(h)[None,:,None], mx.float32), mx.array(uniform,mx.float32),
            mx.array(gaussian(h*.3)[None,:,None], mx.float32), mx.array(flat,mx.int32))


def measure(images):
    h = images[0].height
    w = max(im.width for im in images)
    n = len(images)
    widths = mx.array([im.width for im in images], dtype=mx.int32)[:,None]
    pixels = np.zeros((n,h,w), dtype=np.uint8)
    for i,im in enumerate(images):
        pixels[i,:,:im.width] = np.asarray(im)
    data = mx.array(pixels)
    x = mx.arange(w)[None,:]
    keep = x < widths
    white = mx.max(data, axis=(1,2), keepdims=True)
    ink = mx.where(keep[:,None,:], white-data, 0).astype(mx.float32)
    ink = ink / mx.maximum(mx.max(ink,axis=(1,2),keepdims=True),1)
    vert, horiz, box, center_filter, flat = filters(h)
    sm = mx.conv1d((vert @ ink).reshape(n*h,w,1), horiz, padding=horiz.shape[1]//2).reshape(n,h,w)
    # The tiny box-filter term uses each line's actual width, not the batch width.
    prefix = mx.pad(mx.cumsum(box @ (sm * keep[:,None,:]),axis=2),((0,0),(0,0),(1,0)))
    left = x-widths//2
    def at(pos):
        return mx.take_along_axis(prefix,mx.clip(pos,0,w)[:,None,:],axis=2)
    sm = sm + .001*(at(left+widths)-at(left))/widths[:,None,:]
    peak = mx.argmax(sm,axis=1).astype(mx.float32)
    # Reflect at each real edge, matching scipy.ndimage's default mode.
    r = center_filter.shape[1]//2
    j = mx.arange(-r,w+r)[None,:] % (2*widths)
    reflected = mx.take_along_axis(peak,mx.minimum(j,2*widths-1-j),axis=1)
    center = mx.conv1d(reflected[:,:,None],center_filter)[:,:,0].astype(mx.int32)
    changes = mx.cumsum((reflected[:,1:] != reflected[:,:-1]).astype(mx.int32),axis=1)
    constant = changes[:,2*r-1:] == mx.pad(changes[:,:w-1],((0,0),(1,0)))
    center = mx.where(constant,flat[peak.astype(mx.int32)],center)
    dist = mx.abs(mx.arange(h)[None,:,None]-center[:,None,:])
    count = mx.sum(ink>0,axis=(1,2))
    radius = 1 + (4*mx.sum(mx.where(ink>0,dist,0),axis=(1,2)))//mx.maximum(count,1).astype(mx.int32)
    return data, widths, white, center, radius


@lru_cache(maxsize=1)
def sampler():
    # Bilinear interpolation needs a different column center for each x neighbor.
    return mx.fast.metal_kernel(name='kraken_line_sample',
        input_names=['src','widths','white','center','radius'],output_names=['dst'],
        source='''
        int x = thread_position_in_grid.x, y = thread_position_in_grid.y;
        int i = thread_position_in_grid.z;
        int H = src_shape[1], W = src_shape[2], w = widths[i], r = radius[i];
        int offset = (i * TARGET + y) * threads_per_grid.x + x;
        int sx = x * (2*r), sy = y * (2*r);
        float bg = white[i];
        if (sx > (w-1)*TARGET || sy > (2*r-1)*TARGET) {
            dst[offset] = white[i]; return;
        }
        int a = sx / TARGET, b = sy / TARGET;
        float fx = float(sx % TARGET)/TARGET, fy = float(sy % TARGET)/TARGET;
        float vals[2];
        for (int k=0;k<2;k++) {
            int col = min(a+k,w-1);
            int row = b + center[i*W+col] - r;
            int p = (i*H+row)*W+col;
            float top = row>=0 && row<H ? float(src[p]) : bg;
            float bot = row>=-1 && row+1<H ? float(src[p+W]) : bg;
            vals[k] = top + fy*(bot-top);
        }
        dst[offset] = uchar(clamp(vals[0] + fx*(vals[1]-vals[0]),0.0f,255.0f));
        ''')


def dewarp(lines, target=120):
    """Normalize line crops on GPU, preserving input order and returning PIL L images."""
    groups = defaultdict(list)
    for i,im in enumerate(lines):
        if im.mode != 'L':
            raise ValueError('Expected grayscale input')
        groups[im.height].append(i)
    batches = [(ids,measure([lines[i] for i in ids])) for ids in groups.values()]
    mx.eval([t[-1] for _,t in batches])
    outputs = []
    for ids,tensors in batches:
        radii = tensors[-1].tolist()
        widths = [int(target/(2*r)*lines[i].width) for i,r in zip(ids,radii)]
        stride = max(widths)
        shape = (len(ids),target,stride)
        result, = sampler()(inputs=list(tensors),template=[('TARGET',target)],
                           grid=shape[::-1],threadgroup=(32,8,1),output_shapes=[shape],output_dtypes=[mx.uint8])
        outputs.append((ids,widths,result))
    mx.eval([a for _,_,a in outputs])
    normalized = [None]*len(lines)
    for ids,widths,output in outputs:
        for i,w,row in zip(ids,widths,np.asarray(output)):
            normalized[i] = Image.fromarray(np.ascontiguousarray(row[:,:w]))
    return normalized
