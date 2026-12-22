"""Counts multiply-accumulates in released MediaPipe .tflite graphs from tensor shapes only (the weight values are
never used). Conv2D: out_h*out_w*cout*kh*kw*cin; DepthwiseConv2D: out_h*out_w*cout*kh*kw; FullyConnected: in*out;
TransposeConv: in_h*in_w*cin*kh*kw*cout. FLOP = 2 x MAC. The .tflite files are deleted after counting."""
import sys, os, json
import tflite
from tflite.BuiltinOperator import BuiltinOperator as B
names = {v: k for k, v in B.__dict__.items() if not k.startswith("_")}
res = {}
for path in sys.argv[1:]:
    m = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0); g = m.Subgraphs(0)
    shp = lambda i: list(g.Tensors(i).ShapeAsNumpy()) if i >= 0 else []
    macs = 0; byop = {}; params = 0
    for j in range(g.OperatorsLength()):
        op = g.Operators(j); code = m.OperatorCodes(op.OpcodeIndex())
        c = max(code.BuiltinCode(), code.DeprecatedBuiltinCode()); n = names.get(c, str(c))
        ins = [op.Inputs(k) for k in range(op.InputsLength())]; outs = [op.Outputs(k) for k in range(op.OutputsLength())]
        if n == "CONV_2D":
            o = shp(outs[0]); w = shp(ins[1]); v = o[1] * o[2] * w[0] * w[1] * w[2] * w[3]; params += w[0]*w[1]*w[2]*w[3]
        elif n == "DEPTHWISE_CONV_2D":
            o = shp(outs[0]); w = shp(ins[1]); v = o[1] * o[2] * w[1] * w[2] * w[3]; params += w[1]*w[2]*w[3]
        elif n == "FULLY_CONNECTED":
            w = shp(ins[1]); x = shp(ins[0]); rows = 1
            for d in x[:-1]: rows *= d
            v = rows * w[0] * w[1]; params += w[0]*w[1]
        elif n == "TRANSPOSE_CONV":
            w = shp(ins[1]); x = shp(ins[2]); v = x[1] * x[2] * x[3] * w[0] * w[1] * w[2]; params += w[0]*w[1]*w[2]*w[3]
        else:
            v = 0
        if v: byop[n] = byop.get(n, 0) + int(v); macs += int(v)
    inp = shp(g.Inputs(0))
    key = os.path.basename(path).replace(".tflite", "")
    res[key] = dict(macs=macs, flop=2 * macs, params=int(params), input=[int(x) for x in inp], by_op=byop)
    print(f"{key:22s} input {inp}  GMAC {macs/1e9:.4f}  weights(M) {params/1e6:.2f}  {byop}")
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "counts_tflite.json"), "w"), indent=1)
