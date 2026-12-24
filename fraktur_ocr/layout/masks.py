"""Eynollah region inference and boundary suppression."""
import sys
import cv2
import numpy as np
from skimage.morphology import skeletonize
from fraktur_ocr.layout.tiles import blended_scores


def runtime():
    # Only the reference path needs ONNX Runtime.
    sys.path.insert(0, 'tmp/line-search/runtime')
    try:
        import onnxruntime
        return onnxruntime
    finally:
        sys.path.pop(0)


def infer(model,gray,kind):
    inp=model.get_inputs()[0]
    return region_mask(gray, kind, inp.shape[1:3], lambda tile: model.run(None, {inp.name: tile[None]})[0][0])


def region_mask(gray, kind, size, predict_tile, batch_size=1):
    h, w = size
    width=max(1200,w);height=round(gray.shape[0]*width/gray.shape[1])
    im=cv2.resize(gray,(width,height),interpolation=cv2.INTER_AREA)
    if height < h:
        im = cv2.copyMakeBorder(im, 0, h - height, 0, 0, cv2.BORDER_CONSTANT, value=255)
    scores = blended_scores(im, size, predict_tile, batch_size)[:height]
    assert np.allclose(scores.sum(2),1,atol=.001)
    classes=scores.argmax(2)
    if kind=='main':
        border=skeletonize(scores[:,:,4]>=.1).astype('B')
        mask=(classes==1)&(cv2.dilate(border,np.ones((3,3),'B'))==0)
    else:mask=np.isin(classes,[1,2,3])
    return cv2.resize(mask.astype('B'),(2000,round(gray.shape[0]*2000/gray.shape[1])),interpolation=cv2.INTER_NEAREST)
