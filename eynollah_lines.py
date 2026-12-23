"""Standalone Eynollah textline ONNX inference; no region classification."""
from functools import cache
import cv2
import numpy as np
from skimage.morphology import skeletonize


@cache
def session():
    cv2.setNumThreads(6)
    return cv2.dnn.readNetFromONNX('models/eynollah-textline.onnx')


def starts(size, tile):
    step = tile - 2 * (tile // 10)
    return np.linspace(0, size-tile, 1+int(np.ceil((size-tile)/step)), dtype=int)


def cpu_tile(tile):
    model = session()
    model.setInput(tile[None])
    return model.forward()[0]


def line_mask(im, predict_tile=cpu_tile):
    # Fixed 3-column scale. Blend overlapping predictions before applying
    # Eynollah's 0.1 artificial-boundary threshold, skeleton + 3x3 dilation.
    h = w = 672
    width = 2000
    height = round(im.height*width/im.width)
    gray = cv2.resize(np.asarray(im), (width,height), interpolation=cv2.INTER_AREA)
    scores = np.zeros((height,width,3), np.float32)
    weight = np.zeros((height,width), np.float32)
    window = np.maximum(.001, np.outer(np.hanning(h),np.hanning(w))).astype('f')
    for y in starts(height,h):
        for x in starts(width,w):
            rect = np.s_[y:y+h,x:x+w]
            tile = cv2.cvtColor(gray[rect],cv2.COLOR_GRAY2RGB).astype('f') / 255
            pred = predict_tile(tile)
            assert np.allclose(pred.sum(axis=2), 1, atol=1e-4)
            scores[rect] += pred*window[:,:,None]
            weight[rect] += window
    scores /= weight[:,:,None]
    boundary = skeletonize(scores[:,:,2] >= .1)
    border = cv2.dilate(boundary.astype('B'),np.ones((3,3),'B'))
    mask = ((scores.argmax(2)==1) & (border==0)).astype('B')
    return mask


def predict(im, folder):
    mask = line_mask(im)
    cv2.imwrite(str(folder/'mask.png'),mask*255)
    return cv2.resize(mask,im.size,interpolation=cv2.INTER_NEAREST)
