"""Width-sorted German Print inference with Kraken preprocessing and Rust CTC."""
import mlx.core as mx
from PIL import Image
import torch
from kraken.configs import RecognitionInferenceConfig
from kraken.models.ctc import ImageInputTransforms
from kraken.tasks import RecognitionTaskModel

from . import mlx_german_print as net
from .ctc import analyze, combine, rust_module


def load(threads=8):
    mx.enable_compile()
    net._step = mx.compile(net._step)
    model = RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    cfg = model.resolve_config(RecognitionInferenceConfig(
        num_line_workers=0, accelerator='cpu', device=1, num_threads=3, batch_size=96))
    engine = net.GermanPrint.load('models/german_print_fp16.safetensors')
    # Kraken labels are 1..N with blank 0; Rust expects blank last.
    vocab = [engine.chars[i] for i in range(1, len(engine.chars) + 1)] + ['']
    decoder = rust_module().Decoder(vocab, threads)
    return cfg, engine, decoder


@torch.inference_mode()
def recognize(crops, cfg, engine, decoder):
    # Keep Kraken's padding and tensor conversion, replacing the first three
    # grayscale/dewarp operations with proportional Lanczos on our gray crops.
    ops = ImageInputTransforms(1, 120, 0, 1, (cfg.padding, 0), True).transforms[3:]
    order = sorted(range(len(crops)), key=lambda i: crops[i].width / crops[i].height)
    results = [None] * len(crops)
    for start in range(0, len(order), cfg.batch_size):
        indices = order[start:start + cfg.batch_size]
        tensors = []
        for i in indices:
            crop = crops[i]
            line = crop.resize((int(crop.width * 120 / crop.height), 120), Image.Resampling.LANCZOS)
            for op in ops:
                line = op(line)
            tensors.append(line)
        widths = [t.shape[2] for t in tensors]
        width = max(widths)
        inputs = torch.stack([torch.nn.functional.pad(t, (0, width - t.shape[2])) for t in tensors])
        logits, sizes = engine.forward_mlx(inputs, torch.LongTensor(widths))
        logits = mx.concatenate([logits[..., 1:], logits[..., :1]], axis=-1)
        probs = mx.softmax(logits, axis=-1, precise=True)
        for i, piece in zip(indices, analyze(decoder, probs, sizes.tolist()), strict=True):
            results[i] = combine([piece])
    return results
