"""Page-level control without a paper field; test its soft mask as well."""
import cv2
from PIL import Image
import numpy as np
from .tones import parent, OUT
from .stress import PAGES
from .layout import run
from pathlib import Path

if __name__=='__main__':
    for n in PAGES:
        with Image.open(Path('tmp/phase-l')/('page'+n)/'source.jpg') as im:
            a=parent().artwork_levels(im.convert('L'),{})
        assert cv2.imwrite(str(OUT/f'{n}-A2.png'),np.asarray(a))
    run(['A2','A12'])
