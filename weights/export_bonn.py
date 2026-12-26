"""Export both SHA-pinned Chronicling Germany Kraken releases to MLX FP32."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from fraktur_ocr.bonn import SOURCES, paths, sha256
from fraktur_ocr.recognition.bonn import Bonn, gp


def export(source, target, date):
    if sha256(source) != SOURCES[date]:
        raise ValueError(f'Unexpected checkpoint for {date}: {source}')
    model = gp.RecognitionTaskModel.load_model(str(source)).eval()
    cfg = model.resolve_config(gp.RecognitionInferenceConfig(
        num_line_workers=0, accelerator='cpu', device=1, num_threads=2, batch_size=4))
    net = model.net
    converted = Bonn(net, 'float32')
    metadata = dict(source_sha256=SOURCES[date], codec=json.dumps(net.codec.c2l, ensure_ascii=False),
                    vgsl=net.spec, padding=str(cfg.padding), one_channel_mode=net.one_channel_mode)
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        converted.save(temp, metadata)
        restored = Bonn.load(temp, date)
        if restored.fingerprint() != converted.fingerprint():
            raise ValueError(f'Round-trip failed: {date}')
        temp.replace(target)
    print(target, restored.fingerprint())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Contains DATE/ocr.mlmodel for each release')
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    for date, path in paths(args.output).items():
        export(args.source / date / 'ocr.mlmodel', path, date)


if __name__ == '__main__':
    main()
