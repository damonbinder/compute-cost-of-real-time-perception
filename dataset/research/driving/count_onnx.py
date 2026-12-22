"""Count multiply-accumulates in an ONNX graph (Conv, ConvTranspose, MatMul, Gemm).
FLOP = 2 x MAC. Norms, activations, pooling and element-wise ops are not counted.
Usage: python -I count_onnx.py model.onnx"""
import sys, collections
import onnx
from onnx import shape_inference, numpy_helper

path = sys.argv[1]
m = onnx.load(path)
print("inputs:")
for i in m.graph.input:
    dims = [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
    print("  ", i.name, dims, i.type.tensor_type.elem_type)
print("outputs:", [o.name for o in m.graph.output])
m = shape_inference.infer_shapes(m)
shapes = {}
for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
    shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
for init in m.graph.initializer:
    shapes[init.name] = list(init.dims)
nparams = sum(int(__import__('numpy').prod(i.dims)) for i in m.graph.initializer)
print("parameters in initializers:", nparams)

tot = collections.Counter(); missing = 0
for n in m.graph.node:
    op = n.op_type
    if op in ("Conv", "ConvTranspose"):
        w = shapes.get(n.input[1]); y = shapes.get(n.output[0]); x = shapes.get(n.input[0])
        if not w or not y or 0 in y:
            missing += 1; continue
        k = 1
        for d in w[2:]: k *= d
        if op == "Conv":
            pos = 1
            for d in y[2:]: pos *= d
            mac = y[0] * pos * w[0] * w[1] * k
        else:
            pos = 1
            for d in x[2:]: pos *= d
            mac = x[0] * pos * w[0] * w[1] * k
        tot[op] += mac
    elif op in ("MatMul", "Gemm"):
        a = shapes.get(n.input[0]); b = shapes.get(n.input[1]); y = shapes.get(n.output[0])
        if not a or not b or not y or 0 in y or 0 in a:
            missing += 1; continue
        kdim = a[-1] if not (op == "Gemm" and any(at.name == "transA" and at.i for at in n.attribute)) else a[0]
        out = 1
        for d in y: out *= d
        tot[op] += out * kdim
for k, v in tot.items():
    print(f"{k:14s} {v:.4g} MAC")
print(f"TOTAL {sum(tot.values()):.4g} MAC = {2*sum(tot.values()):.4g} FLOP per pass; nodes with unknown shapes: {missing}")
