"""生成 310B 稠密注意力基线 ONNX 图（BSH 拆成 [BH, S, D]）。

图：O = Softmax(scale * (Q @ K^T)) @ V，全 fp16。
运行环境：本地 Windows Python（需 onnx）。

用法：
  python gen_attn_onnx.py [BH] [S] [D] [输出路径]
  默认 BH=8 S=256 D=64
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))


def build(bh, s, d, out):
    scale = 1.0 / np.sqrt(d)
    q = helper.make_tensor_value_info("Q", TensorProto.FLOAT16, [bh, s, d])
    k = helper.make_tensor_value_info("K", TensorProto.FLOAT16, [bh, s, d])
    v = helper.make_tensor_value_info("V", TensorProto.FLOAT16, [bh, s, d])
    o = helper.make_tensor_value_info("O", TensorProto.FLOAT16, [bh, s, d])

    scale_init = numpy_helper.from_array(np.array(scale, dtype=np.float16), name="scale")

    nodes = [
        helper.make_node("Transpose", ["K"], ["Kt"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["Q", "Kt"], ["S0"]),
        helper.make_node("Mul", ["S0", "scale"], ["S1"]),
        helper.make_node("Softmax", ["S1"], ["P"], axis=-1),
        helper.make_node("MatMul", ["P", "V"], ["O"]),
    ]

    graph = helper.make_graph(
        nodes, "dense_attention", [q, k, v], [o], initializer=[scale_init]
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=7,
        producer_name="b310_attn_baseline",
    )
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print("saved %s %d bytes (BH=%d S=%d D=%d scale=%.6f)"
          % (out, os.path.getsize(out), bh, s, d, scale))


def main():
    bh = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    d = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    out = sys.argv[4] if len(sys.argv) > 4 else os.path.join(
        HERE, "attn_dense.onnx" if (bh, s, d) == (8, 256, 64) else "attn_dense_%d_%d_%d.onnx" % (bh, s, d)
    )
    build(bh, s, d, out)


if __name__ == "__main__":
    main()
