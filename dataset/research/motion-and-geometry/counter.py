"""Shared counter for the scene-task networks.

fvcore FlopCountAnalysis traces a model and counts one unit per multiply-accumulate (MAC)
in convolutions, linear layers and matrix products (matmul / bmm / einsum / addmm / mm).
Two handles are added here so attention products are not missed:
  aten::scaled_dot_product_attention  -> Q.K^T plus A.V products
  aten::_native_multi_head_attention  -> in-projection, Q.K^T, A.V, out-projection
Counted but NOT included in `macs`: normalisation, pooling, upsampling (fvcore reports them).
Not counted at all: activations, element-wise adds/multiplies, softmax, max-pool, grid_sample
(the bilinear sampling inside deformable attention), RoIAlign, top-k, NMS and other box
post-processing. FLOP = 2 x MACs. No pretrained weights are loaded.
"""
import os, warnings, logging
os.environ.setdefault("TIMM_FUSED_ATTN", "0")
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import torch
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape
from collections import Counter
from math import prod

MAC_OPS = {"conv", "linear", "matmul", "bmm", "einsum", "addmm", "mm", "sdpa", "native_mha", "baddbmm"}

def sdpa_handle(inputs, outputs):
    q, k, v = get_shape(inputs[0]), get_shape(inputs[1]), get_shape(inputs[2])
    batch = prod(q[:-2]); n, d = q[-2], q[-1]; m = k[-2]; dv = v[-1]
    return Counter({"sdpa": batch * n * m * (d + dv)})

def native_mha_handle(inputs, outputs):
    q = get_shape(inputs[0]); k = get_shape(inputs[1])   # batch_first inside the fast path: (B, L, E)
    b, l, e = q; s = k[1]
    return Counter({"native_mha": b * (l * e * e + 2 * s * e * e + 2 * l * s * e + l * e * e)})

def baddbmm_handle(inputs, outputs):
    a, b = get_shape(inputs[1]), get_shape(inputs[2])
    return Counter({"baddbmm": a[0] * a[1] * a[2] * b[2]})

class Wrap(torch.nn.Module):
    """Flattens any output structure to a tuple of tensors so it can be traced."""
    def __init__(s, m, fn=None): super().__init__(); s.m = m; s.fn = fn
    def forward(s, *a):
        out = s.fn(s.m, *a) if s.fn else s.m(*a)
        ts = []
        def walk(o):
            if torch.is_tensor(o): ts.append(o)
            elif isinstance(o, dict): [walk(v) for v in o.values()]
            elif isinstance(o, (list, tuple)): [walk(v) for v in o]
            elif hasattr(o, "__dict__"): [walk(v) for v in vars(o).values()]
        walk(out)
        return tuple(t for t in ts if t.numel() > 0)   # every output, so tracing keeps every branch

def count(model, inputs, fn=None, wrap=True):
    model.eval()
    if torch.is_tensor(inputs): inputs = (inputs,)
    with torch.no_grad():
        fca = FlopCountAnalysis(Wrap(model, fn) if wrap else model, inputs)
        fca.set_op_handle("aten::scaled_dot_product_attention", sdpa_handle)
        fca.set_op_handle("aten::_native_multi_head_attention", native_mha_handle)
        fca.set_op_handle("aten::baddbmm", baddbmm_handle)
        fca.unsupported_ops_warnings(False); fca.uncalled_modules_warnings(False)
        by = dict(fca.by_operator()); skipped = dict(fca.unsupported_ops())
    macs = sum(v for k, v in by.items() if k in MAC_OPS)
    return dict(macs=int(macs), flop=int(2 * macs), params=int(sum(p.numel() for p in model.parameters())),
                by_operator={k: int(v) for k, v in by.items()},
                skipped_ops={k: int(v) for k, v in skipped.items()})
