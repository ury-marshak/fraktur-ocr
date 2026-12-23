"""Convert the pinned Eynollah v0.9.1 ResNet/ViT/U-Net graphs for fraktur_ocr.layout.network."""
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import onnx
from onnx.numpy_helper import to_array

HASHES = {
    'main': 'cba9bf1b53dd53b0c537496bf4b834a9edf1f374a117cbc974df2ff4ebf299a4',
    'textline': 'bc6575898c41bba852b3c5367c92add6663ba121e45c325fe770e1cc05241e5c',
}


def export(kind):
    path = Path(f'models/eynollah-{kind}.onnx')
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    # Graph boundaries and tf2onnx transforms below are specific to these artifacts.
    if digest != HASHES[kind]:
        raise ValueError(f'Unsupported graph: {path}')
    graph = onnx.load(path).graph
    nodes = graph.node
    const = {t.name: to_array(t) for t in graph.initializer}
    producers = {v: i for i, n in enumerate(nodes) for v in n.output}
    w, ops = {}, []
    size = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim[1:3]]

    # Preserve the residual and skip edges, including the pre-normalization
    # first convolution skip. Operate in NHWC throughout, omitting transposes.
    for i in [*range(61, 182), *range(1158, 1182)]:
        node = nodes[i]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        inputs = [producers[x] for x in node.input if x in producers]
        args = {}
        key = str(i)
        if node.op_type == 'Conv':
            kernel, bias = [const[x] for x in node.input[1:]]
            w[key+'.w'] = kernel.transpose(0, 2, 3, 1)
            w[key+'.b'] = bias
            args = dict(stride=attrs['strides'][0], padding=attrs.get('pads', [0])[0])
        elif node.op_type == 'BatchNormalization':
            gamma, beta, mean, var = [const[x] for x in node.input[1:]]
            w[key+'.w'] = gamma / np.sqrt(var + attrs['epsilon'])
            w[key+'.b'] = beta - mean * w[key+'.w']
        elif node.op_type not in ('Add', 'Relu', 'MaxPool', 'Pad', 'Concat', 'Resize', 'Softmax'):
            raise ValueError(node.name)
        ops.append((i, node.op_type, inputs, args))

    # Patches are 1x1. The six blocks each have two pre-norms and a GELU MLP.
    w['project.w'] = const[nodes[198].input[1]]
    w['project.b'] = const[nodes[200].input[1]]
    w['positions'] = const[nodes[201].input[1]]
    # Attention/MLP residual adds delimit blocks regardless of Gemm ordering.
    index = {node.name: i for i, node in enumerate(nodes)}
    start = 202
    for block in range(6):
        end = index[f'model_1/add_{17 + 2*block}/add']
        for node in nodes[start:end]:
            if node.op_type != 'Add' or '/multi_head_attention' not in node.name or not node.name.endswith('/add'):
                continue
            part = node.name.split('/')[-2]
            key = f'{block}.{part}'
            w[key+'.b'] = const[node.input[1]].reshape(-1)
            # Query, key and value appear in different orders in the two graphs.
            ref = node.input[0]
            while ref in producers:
                op = nodes[producers[ref]]
                if op.op_type not in ('Reshape', 'Squeeze', 'Gemm'):
                    raise ValueError(op.name)
                ref = op.input[int(op.op_type == 'Gemm')]
            w[key+'.w'] = const[ref].reshape((64, 384) if part == 'attention_output' else (384, 64)).T
        for j in range(2):
            norm_id = 2*block + j
            prefix = 'model_1/layer_normalization' + (f'_{norm_id}' if norm_id else '')
            mul = nodes[index[prefix + '/batchnorm/mul']]
            sub = nodes[index[prefix + '/batchnorm/sub']]
            w[f'{block}.norm{j}.w'] = const[mul.input[1]]
            w[f'{block}.norm{j}.b'] = const[sub.input[0]]
            dense = f'model_1/dense_{norm_id + 1}'
            w[f'{block}.dense{j}.w'] = const[nodes[index[dense + '/Tensordot/MatMul']].input[1]]
            w[f'{block}.dense{j}.b'] = const[nodes[index[dense + '/BiasAdd']].input[1]]
        start = end + 1
    tensors = {k: mx.array(np.ascontiguousarray(v)) for k, v in w.items()}
    output = path.with_suffix('.safetensors')
    mx.save_safetensors(str(output), tensors, metadata=dict(ops=json.dumps(ops), size=json.dumps(size), sha256=digest))
    print(output, size, len(tensors), flush=True)


if __name__ == '__main__':
    for name in HASHES:
        export(name)
