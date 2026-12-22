"""Video object segmentation: counted encoders plus arithmetic for the attention/memory parts.
Cutie-base (Cheng et al. 2023): ResNet-50 query encoder (stages 1-3, stride 16) every frame; ResNet-18 mask encoder
(stages 1-3) per object every r=5 frames. SAM 2 (Hiera-B+): trunk counted in count_part2.py; FPN neck counted here;
memory attention from the released sam2.1_hiera_b+.yaml (d=256, ffn 2048, 4 layers, kv_in_dim 64, 7 memories) by arithmetic."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, torch.nn as nn, torchvision
from counter import count
torch.set_grad_enabled(False)
out = {}
def rec(key, macs, note, params=0):
    out[key] = dict(macs=int(macs), flop=int(2 * macs), params=int(params), note=note)
    print(f"{key:36s} GMAC {macs/1e9:9.2f}  {note}", flush=True)
H, W = 480, 864   # DAVIS 480p frame 480x854 padded to a multiple of 16
def trunk(name, cin):
    r = getattr(torchvision.models, name)(weights=None)
    if cin != 3: r.conv1 = nn.Conv2d(cin, 64, 7, 2, 3, bias=False)
    return nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
q = count(trunk("resnet50", 3), torch.zeros(1, 3, H, W)); rec("cutie_query_encoder_r50_l1-3", q["macs"], "every frame", q["params"])
m = count(trunk("resnet18", 5), torch.zeros(1, 5, H, W)); rec("cutie_mask_encoder_r18_l1-3_per_call", m["macs"], "image+2 mask channels (approx.)", m["params"])
objs = 59 / 30   # DAVIS 2017 val: 59 objects in 30 sequences (DAVIS 2017 paper Table 1)
rec("cutie_mask_encoder_per_frame_avg", m["macs"] * objs / 5, f"{objs:.2f} objects, every 5th frame")
# object transformer: L=3 blocks, C=256, pixel FFN = two 3x3 convs 256->256 at stride 16 (30x54 = 1620 px), per object;
# query FFN on N=16 queries (2-layer MLP, hidden 2048) and query-pixel cross attention (both directions) per object.
P = (H // 16) * (W // 16); C = 256
pix_ffn = 2 * P * C * C * 9; qffn = 16 * 2 * C * 2048; xattn = 2 * (4 * P * C * C // 4 + 2 * 16 * P * C)  # rough
rec("cutie_object_transformer_per_frame_est", 3 * (pix_ffn + qffn + xattn) * objs, "3 blocks per object, pixel FFN dominates (estimate)")
# SAM 2 neck: 1x1 conv lateral projections of the four Hiera-B+ stages to 256 channels
neck = 896 * 256 * 32 * 32 + 448 * 256 * 64 * 64 + 224 * 256 * 128 * 128 + 112 * 256 * 256 * 256
rec("sam2_fpn_neck_laterals", neck, "1x1 convs from stages 1-4 to d=256 (scalp=1 drops the coarsest output, counted anyway)")
Nq = 64 * 64; d = 256; Nm = 7 * 4096 + 16 * 4; kv = 64; ffn = 2048
self_attn = 4 * Nq * d * d + 2 * Nq * Nq * d
cross = 2 * Nq * d * d + 2 * Nm * kv * d + 2 * Nq * Nm * d
mlp = 2 * Nq * d * ffn
rec("sam2_memory_attention_per_object", 4 * (self_attn + cross + mlp), f"4 layers; self-attn {self_attn/1e9:.1f}, cross-attn {cross/1e9:.1f}, MLP {mlp/1e9:.1f} GMAC per layer; {Nm} memory tokens")
json.dump(out, open(os.path.join(HERE, "counts_part3.json"), "w"), indent=1)
