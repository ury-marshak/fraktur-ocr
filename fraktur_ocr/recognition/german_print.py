"""Run width-sorted German Print inference with proportional line resizing."""
from unittest.mock import patch

import mlx.core as mx
from PIL import Image
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import BBoxLine, Segmentation
from kraken.models import ctc
from kraken.tasks import RecognitionTaskModel

from . import mlx_german_print as net


def load():
    mx.enable_compile()
    net._step = mx.compile(net._step)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    cfg = model.resolve_config(RecognitionInferenceConfig(
        num_line_workers=0, accelerator='cpu', device=1, num_threads=3, batch_size=96))
    return model, cfg, net.GermanPrint.load('models/german_print_fp16.safetensors')


class ResizeLine(ctc.ImageInputTransforms):
    """Replace Kraken 7.3's grayscale/dewarp prefix, retaining tensor conversion."""
    def __call__(self, crop):
        line = crop.resize((int(crop.width * 120 / crop.height), 120), Image.Resampling.LANCZOS)
        for op in self.transforms[3:]:
            line = op(line)
        return line


def recognize(crops, model, cfg, engine):
    # Kraken expects a page and segmentation. Stack the masked grayscale lines
    # without scaling and give it boxes in increasing normalized-width order.
    canvas = Image.new('L', (max(c.width for c in crops), sum(c.height for c in crops)), 255)
    boxes = []
    y = 0
    for i, crop in enumerate(crops):
        canvas.paste(crop, (0, y))
        boxes.append(BBoxLine(id=str(i), bbox=(0, y, crop.width, y + crop.height)))
        y += crop.height
    order = sorted(range(len(crops)), key=lambda i: crops[i].width / crops[i].height)
    seg = Segmentation(type='bbox', imagename='page', text_direction='horizontal-lr',
                       script_detection=False, lines=[boxes[i] for i in order])
    texts = [None] * len(crops)
    # The CLI processes pages serially; these Kraken hooks are process-wide.
    with patch.object(ctc, 'ImageInputTransforms', ResizeLine), \
         patch.object(model.net, '_rec_predict', engine.decode):
        predictions = model.predict(im=canvas, segmentation=seg, config=cfg)
        for i, pred in zip(order, predictions, strict=True):
            texts[i] = pred.prediction
    return texts
