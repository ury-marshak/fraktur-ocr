"""Shared line sizing and split rules for the TensorFlow and MLX backends."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


# Eynollah 541c7486, run_cnn and utils/utils_ocr.py, starting at the crop stage.
def split_point(img, height):
    h, w = img.shape[:2]
    if w * height / h < 750:
        return None
    profile = gaussian_filter1d(img[:, :, 0].sum(axis=0), 3)
    peaks, _ = find_peaks(profile, height=0)
    if len(peaks) > 70:
        margin = int(0.06 * w)
        center = peaks[(peaks > int(w / 2 - margin)) & (peaks < int(w / 2 + margin))]
        if center.size:
            return center[np.argmax(profile[center])]
    return None


def normalize(img, height, width):
    h, w = img.shape[:2]
    target = min(int((height / h) * w), width) or w
    canvas = np.full((height, width, 3), 255, np.uint8)
    canvas[:, :target] = cv2.resize(img, (target, height), interpolation=cv2.INTER_NEAREST)
    return (canvas / 255.).astype(np.float32)
