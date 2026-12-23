"""Make a CPU-compatible copy of the degraded TF graph; do not change weights."""
from pathlib import Path
from tensorflow.core.protobuf.saved_model_pb2 import SavedModel
import tensorflow as tf


def cpu_graph(source, dest):
    graph = SavedModel.FromString((source/'saved_model.pb').read_bytes())
    count = 0
    for f in graph.meta_graphs[0].graph_def.library.function:
        for node in list(f.node_def):
            if node.op != 'Conv2D' or node.attr['data_format'].s != b'NCHW':
                continue
            assert list(node.attr['strides'].list.i)==[1]*4
            assert node.attr['padding'].s == b'VALID'
            original = node.name
            def transpose(name, data, perm):
                axes = f.node_def.add(name=name+'_axes',op='Const')
                axes.attr['dtype'].type=tf.int32.as_datatype_enum
                axes.attr['value'].tensor.CopyFrom(tf.make_tensor_proto(perm,tf.int32))
                op=f.node_def.add(name=name,op='Transpose',input=[data,axes.name+':output:0'])
                op.attr['T'].CopyFrom(node.attr['T'])
                op.attr['Tperm'].type=tf.int32.as_datatype_enum
                # FunctionDef consumers of Conv2D and Transpose both use :output:0 (Conv2D may use :output:0).
                return name+':y:0'
            node.input[0]=transpose(original+'_to_nhwc',node.input[0],[0,2,3,1])
            node.name=original+'_cpu'
            node.attr['data_format'].s=b'NHWC'
            node.attr.pop('_output_shapes',None)
            replacement=transpose(original+'_to_nchw',node.name+':output:0',[0,3,1,2])
            for consumer in f.node_def:
                for j,arg in enumerate(consumer.input):
                    if arg==original+':output:0':consumer.input[j]=replacement
            for key,arg in f.ret.items():
                if arg==original+':output:0':f.ret[key]=replacement
            count+=1
    assert count==5
    dest.mkdir(exist_ok=True)
    (dest/'saved_model.pb').write_bytes(graph.SerializeToString())
    if not (dest/'variables').exists():(dest/'variables').symlink_to((source/'variables').resolve())
    return dest
