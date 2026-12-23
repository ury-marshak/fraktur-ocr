"""Fused FP32 U-Net upsampling and skip concatenation."""
from functools import cache

import mlx.core as mx
import mlx.nn as nn

from fraktur_ocr.layout.network import LayoutNetwork


@cache
def resize_kernel(fused):
    # Each thread writes one NHWC element. Reproduce MLX linear interpolation:
    # half-pixel centers, clipped edges, vertical then horizontal, no contraction.
    source = '''
        #pragma clang fp contract(off)
        uint index = thread_position_in_grid.x;
        uint c = index % (C + S), pixel = index / (C + S);
    '''
    if fused:
        source += '''
        if (c >= C) {
            out[index] = skip[pixel * S + c - C];
            return;
        }
        '''
    source += '''
        uint x = pixel % (2*W), row = pixel / (2*W);
        uint y = row % (2*H), n = row / (2*H);
        uint x0 = (max(1u, x)-1)/2, x1 = min((x+1)/2, uint(W-1));
        uint y0 = (max(1u, y)-1)/2, y1 = min((y+1)/2, uint(H-1));
        float a = x0 == x1 ? 0.f : ((x & 1) ? 0.25f : 0.75f);
        float b = y0 == y1 ? 0.f : ((y & 1) ? 0.25f : 0.75f);
        uint top = (n*H + y0)*W*C+c, bottom = (n*H + y1)*W*C+c;
        float left = (1-b)*src[top+x0*C] + b*src[bottom+x0*C];
        float right = (1-b)*src[top+x1*C] + b*src[bottom+x1*C];
        out[index] = (1-a)*left + a*right;
    '''
    return mx.fast.metal_kernel(name='layout_resize_skip' if fused else 'layout_resize',
                                input_names=['src', 'skip'] if fused else ['src'],
                                output_names=['out'], source=source,
                                compile_options={'math_mode': 'safe'})


def resize2x(x, skip=None):
    n, h, w, c = x.shape
    s = 0 if skip is None else skip.shape[-1]
    if x.dtype != mx.float32 or (skip is not None and
            (skip.shape[:3] != (n, 2*h, 2*w) or skip.dtype != x.dtype)):
        raise ValueError('Expected FP32 NHWC features and a matching double-resolution skip')
    return resize_kernel(skip is not None)(
        inputs=[x] if skip is None else [x, skip],
        template=[('H', h), ('W', w), ('C', c), ('S', s)],
        grid=(n*4*h*w*(c+s), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n, 2*h, 2*w, c+s)], output_dtypes=[mx.float32])[0]


UPSAMPLE = nn.Upsample(scale_factor=2, mode='linear', align_corners=False)


class FusedLayout(LayoutNetwork):
    def __init__(self, kind, arm='E3'):
        if arm not in ('E3', 'E5'):
            raise ValueError(arm)
        super().__init__(kind)
        self.parts = None
        if arm == 'E5':
            kernel = self.w['1178.w']
            self.parts = [mx.contiguous(kernel[..., :64]), mx.contiguous(kernel[..., 64:])]
            mx.eval(*self.parts)

    def decode_features(self, x, skips):
        for i, skip in zip((1162, 1166, 1170, 1174, 1178), skips, strict=True):
            if self.parts is not None and i == 1178:
                # E5 distributes the last convolution over features and skip channels.
                x = mx.conv2d(resize2x(x), self.parts[0], padding=1)
                x = x + mx.conv2d(skip, self.parts[1], padding=1)
            else:
                x = mx.conv2d(resize2x(x, skip), self.w[f'{i}.w'], padding=1)
            x = nn.relu(x + self.w[f'{i}.b'])
        logits = mx.conv2d(x, self.w['1180.w']) + self.w['1180.b']
        return mx.softmax(logits, axis=-1)
