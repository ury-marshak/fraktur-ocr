"""Overlapping tile inference and Eynollah text-line masks."""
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


def blended_scores(gray, size, predict_tile, batch_size=1):
    """Preserve raster order for floating-point blending, even across partial batches."""
    h, w = size
    if batch_size < 1 or h > gray.shape[0] or w > gray.shape[1]:
        raise ValueError('Expected positive batch size and at least one full tile')
    height, width = gray.shape
    window = np.maximum(.001, np.outer(np.hanning(h), np.hanning(w))).astype('f')
    weight = np.zeros_like(gray, dtype='f')
    scores = None
    rects = [np.s_[y:y+h, x:x+w] for y in starts(height, h) for x in starts(width, w)]
    for start in range(0, len(rects), batch_size):
        batch = rects[start:start+batch_size]
        tiles = [cv2.cvtColor(gray[r], cv2.COLOR_GRAY2RGB).astype('f') / 255 for r in batch]
        predictions = [predict_tile(tiles[0])] if batch_size == 1 else predict_tile.batch(np.stack(tiles))
        for rect, pred in zip(batch, predictions, strict=True):
            if scores is None:
                scores = np.zeros((*gray.shape, pred.shape[-1]), np.float32)
            scores[rect] += pred * window[:, :, None]
            weight[rect] += window
    scores /= weight[:, :, None]
    return scores


def line_mask(im, predict_tile=cpu_tile, batch_size=1):
    # Fixed 3-column scale. Blend overlapping predictions before applying
    # Eynollah's 0.1 artificial-boundary threshold, skeleton + 3x3 dilation.
    h = w = 672
    width = 2000
    height = round(im.height*width/im.width)
    gray = cv2.resize(np.asarray(im), (width,height), interpolation=cv2.INTER_AREA)
    if height < h:
        gray = cv2.copyMakeBorder(gray, 0, h - height, 0, 0, cv2.BORDER_CONSTANT, value=255)
    scores = blended_scores(gray, (h, w), predict_tile, batch_size)[:height]
    assert np.allclose(scores.sum(axis=2), 1, atol=1e-4)
    boundary = skeletonize(scores[:,:,2] >= .1)
    border = cv2.dilate(boundary.astype('B'),np.ones((3,3),'B'))
    mask = ((scores.argmax(2)==1) & (border==0)).astype('B')
    return mask
