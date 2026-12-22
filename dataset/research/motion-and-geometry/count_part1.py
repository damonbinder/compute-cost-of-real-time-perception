"""Counts for motion-and-geometry networks built from published architecture descriptions, no weights.
FLOP = 2 x MAC (conv, linear, matmul). Uses counter.py (copied from the still-image collection).
Run with the shared venv: python -I count_part1.py  (from this folder; counter.py is imported by path)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F
from counter import count
torch.set_grad_enabled(False)
out = {}
def rec(key, r, note=""):
    r = {k: v for k, v in r.items() if k in ("macs", "flop", "params")}; r["note"] = note; out[key] = r
    print(f"{key:32s} GMAC {r['macs']/1e9:9.3f}  GFLOP {r['flop']/1e9:9.3f}  params(M) {r['params']/1e6:7.2f}  {note}", flush=True)

# ---------- SiamFC (Bertinetto et al. 2016, Table 1): AlexNet-like, groups=2 on conv2/4/5 ----------
class SiamFCNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(3, 96, 11, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
                            nn.Conv2d(96, 256, 5, 1, groups=2), nn.ReLU(), nn.MaxPool2d(3, 2),
                            nn.Conv2d(256, 384, 3), nn.ReLU(), nn.Conv2d(384, 384, 3, groups=2), nn.ReLU(),
                            nn.Conv2d(384, 256, 3, groups=2))
    def forward(s, x): return s.f(x)
net = SiamFCNet()
z = count(net, torch.zeros(1, 3, 127, 127)); x = count(net, torch.zeros(3, 3, 255, 255))
fz = net(torch.zeros(1, 3, 127, 127)); fx = net(torch.zeros(1, 3, 255, 255))
print("SiamFC feature shapes", fz.shape, fx.shape)
xcorr = 3 * 17 * 17 * fz.shape[1] * fz.shape[2] * fz.shape[3]
rec("siamfc_template_once", z, "exemplar branch 127x127, run once at initialisation")
rec("siamfc_per_frame_3scales", {"macs": x["macs"] + xcorr, "flop": 2 * (x["macs"] + xcorr), "params": x["params"]},
    f"3 search crops 255x255 + cross-correlation ({xcorr} MAC)")

# ---------- GOTURN (Held et al. 2016): CaffeNet conv1-5 on two 227x227 crops, 3 FC 4096, output 4 ----------
class CaffeConv(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(3, 96, 11, 4), nn.ReLU(), nn.MaxPool2d(3, 2),
                            nn.Conv2d(96, 256, 5, padding=2, groups=2), nn.ReLU(), nn.MaxPool2d(3, 2),
                            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(), nn.Conv2d(384, 384, 3, padding=1, groups=2), nn.ReLU(),
                            nn.Conv2d(384, 256, 3, padding=1, groups=2), nn.ReLU(), nn.MaxPool2d(3, 2))
    def forward(s, x): return s.f(x)
class GOTURN(nn.Module):
    def __init__(s):
        super().__init__(); s.a = CaffeConv(); s.b = CaffeConv()
        s.fc = nn.Sequential(nn.Linear(2 * 256 * 6 * 6, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(),
                             nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4))
    def forward(s, p, c): return s.fc(torch.cat([s.a(p).flatten(1), s.b(c).flatten(1)], 1))
rec("goturn_per_frame", count(GOTURN(), (torch.zeros(1, 3, 227, 227), torch.zeros(1, 3, 227, 227))),
    "previous-frame crop and current search crop, both 227x227, conv1-5 each, 3xFC4096")

# ---------- Generic ViT block stack for one-stream trackers ----------
class Block(nn.Module):
    def __init__(s, d, heads, mlp):
        super().__init__(); s.h = heads; s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d)
        s.fc1 = nn.Linear(d, int(d * mlp)); s.fc2 = nn.Linear(int(d * mlp), d); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d)
    def forward(s, x):
        B, N, D = x.shape; q, k, v = s.qkv(s.n1(x)).reshape(B, N, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)).softmax(-1); x = x + s.proj((a @ v).transpose(1, 2).reshape(B, N, D))
        return x + s.fc2(F.gelu(s.fc1(s.n2(x))))
class OneStream(nn.Module):
    def __init__(s, d, depth, heads, mlp, extra_tokens=0):
        super().__init__(); s.pe = nn.Conv2d(3, d, 16, 16); s.blocks = nn.Sequential(*[Block(d, heads, mlp) for _ in range(depth)]); s.extra = extra_tokens; s.d = d
    def forward(s, *ims):
        t = [s.pe(im).flatten(2).transpose(1, 2) for im in ims]
        if s.extra: t.append(torch.zeros(1, s.extra, s.d))
        return s.blocks(torch.cat(t, 1))
# OSTrack-256 without candidate elimination: ViT-B, template 128 (64 tokens) + search 256 (256 tokens); head not included
rec("ostrack256_vitb_noCE_backbone", count(OneStream(768, 12, 12, 4.0), (torch.zeros(1, 3, 128, 128), torch.zeros(1, 3, 256, 256))),
    "ViT-B backbone on 320 tokens, no candidate elimination, no box head (published total w/o CE 29.0 GMAC)")
# MixFormerV2-S: 4 layers, dim 768, MLP ratio 1.0, two templates 112 (49 tokens each) + search 224 (196 tokens) + 4 prediction tokens.
# Full attention over all tokens is an upper bound on MixFormer's asymmetric attention.
rec("mixformerv2s_backbone_est", count(OneStream(768, 4, 12, 1.0, extra_tokens=4),
    (torch.zeros(1, 3, 112, 112), torch.zeros(1, 3, 112, 112), torch.zeros(1, 3, 224, 224))),
    "4 layers d768 MLP1.0, 2x49 template + 196 search + 4 prediction tokens, full attention (upper bound)")

# ---------- MEgATrack DetNet-F and KeyNet-F (Han et al. 2020, Tables 4-5) ----------
class IRB(nn.Module):
    def __init__(s, cin, exp, cout, stride):
        super().__init__(); L = []
        if exp != cin: L += [nn.Conv2d(cin, exp, 1), nn.ReLU()]
        L += [nn.Conv2d(exp, exp, 3, stride, 1, groups=exp), nn.ReLU(), nn.Conv2d(exp, cout, 1)]; s.f = nn.Sequential(*L)
        s.res = stride == 1 and cin == cout
    def forward(s, x): y = s.f(x); return x + y if s.res else y
def irbs(spec, cin):
    L = []
    for exp, cout, stride, n in spec:
        for i in range(n): L.append(IRB(cin, exp, cout, stride if i == 0 else 1)); cin = cout
    return nn.Sequential(*L), cin
class DetNetF(nn.Module):
    def __init__(s):
        super().__init__()
        spec = [(96, 32, 2, 1), (96, 32, 1, 1), (192, 64, 2, 1), (384, 64, 1, 2), (384, 64, 2, 1), (384, 64, 1, 3),
                (384, 96, 1, 1), (576, 96, 1, 2), (576, 128, 2, 1), (768, 128, 1, 2), (768, 160, 1, 1)]
        b, c = irbs(spec, 32)
        s.f = nn.Sequential(nn.AvgPool2d(4, 4), nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), b)
        s.h1 = nn.Conv2d(160, 4, 1); s.h2 = nn.Conv2d(160, 2, 1); s.h3 = nn.Conv2d(160, 2, 1)
    def forward(s, x): f = s.f(x); return s.h1(f), s.h2(f), s.h3(f)
class KeyNetF(nn.Module):
    def __init__(s):
        super().__init__()
        b1, c1 = irbs([(1, 32, 1, 1), (96, 32, 2, 1), (192, 32, 1, 1), (192, 64, 2, 1), (384, 64, 1, 2)], 32)
        s.img = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), b1)
        s.kp = nn.Linear(63, 4608)
        b2, c2 = irbs([(384, 64, 1, 2), (384, 64, 1, 3), (384, 96, 1, 1), (480, 96, 1, 2), (576, 128, 2, 1), (768, 128, 1, 2), (768, 160, 1, 1)], 96)
        s.fused = b2
        s.hm = nn.Sequential(nn.Conv2d(160, 63, 3, 1, 2), nn.ReLU(), nn.ConvTranspose2d(63, 42, 2, 2), nn.Conv2d(42, 21, 3, 1, 2))
        s.dist = nn.Sequential(nn.AvgPool2d(6, 6), nn.Conv2d(160, 378, 1))
    def forward(s, im, kp):
        a = s.img(im); k = s.kp(kp).reshape(1, 32, 12, 12)
        f = s.fused(torch.cat([a, k], 1)); return s.hm(f), s.dist(f)
d = DetNetF(); print("DetNet-F out", [t.shape for t in d(torch.zeros(1, 1, 480, 640))])
k = KeyNetF(); print("KeyNet-F out", [t.shape for t in k(torch.zeros(1, 1, 96, 96), torch.zeros(1, 63))])
rec("megatrack_detnetF_one_image", count(d, torch.zeros(1, 1, 480, 640)), "one 640x480 mono image (avg-pooled to 160x120 inside)")
rec("megatrack_keynetF_one_crop", count(k, (torch.zeros(1, 1, 96, 96), torch.zeros(1, 63))), "one 96x96 crop + 63-d keypoint vector")

# ---------- FlowNetS (Dosovitskiy et al. 2015), layer config of the flownet2-pytorch reference, 6 input channels ----------
def cv(i, o, k=3, s=1): return nn.Sequential(nn.Conv2d(i, o, k, s, (k - 1) // 2), nn.LeakyReLU(0.1))
def dc(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.LeakyReLU(0.1))
class FlowNetS(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = cv(6, 64, 7, 2); s.c2 = cv(64, 128, 5, 2); s.c3 = nn.Sequential(cv(128, 256, 5, 2), cv(256, 256))
        s.c4 = nn.Sequential(cv(256, 512, 3, 2), cv(512, 512)); s.c5 = nn.Sequential(cv(512, 512, 3, 2), cv(512, 512))
        s.c6 = nn.Sequential(cv(512, 1024, 3, 2), cv(1024, 1024))
        s.d5, s.d4, s.d3, s.d2 = dc(1024, 512), dc(1026, 256), dc(770, 128), dc(386, 64)
        s.p6, s.p5, s.p4, s.p3, s.p2 = [nn.Conv2d(c, 2, 3, 1, 1) for c in (1024, 1026, 770, 386, 194)]
        s.u6, s.u5, s.u4, s.u3 = [nn.ConvTranspose2d(2, 2, 4, 2, 1, bias=False) for _ in range(4)]
    def forward(s, x):
        o1 = s.c1(x); o2 = s.c2(o1); o3 = s.c3(o2); o4 = s.c4(o3); o5 = s.c5(o4); o6 = s.c6(o5)
        f6 = s.p6(o6); c5 = torch.cat([o5, s.d5(o6), s.u6(f6)], 1)
        f5 = s.p5(c5); c4 = torch.cat([o4, s.d4(c5), s.u5(f5)], 1)
        f4 = s.p4(c4); c3 = torch.cat([o3, s.d3(c4), s.u4(f4)], 1)
        f3 = s.p3(c3); c2 = torch.cat([o2, s.d2(c3), s.u3(f3)], 1)
        return s.p2(c2)
rec("flownets_448x1024", count(FlowNetS(), torch.zeros(1, 6, 448, 1024)), "Sintel frame 436x1024 padded to 448x1024")
rec("flownets_384x1280", count(FlowNetS(), torch.zeros(1, 6, 384, 1280)), "KITTI frame 375x1242 padded to 384x1280")

# ---------- RAFT (torchvision definitions, no weights) ----------
from torchvision.models.optical_flow import raft_large, raft_small
for name, fn, hw, it in [("raft_large_sintel_440x1024_32it", raft_large, (440, 1024), 32),
                         ("raft_large_kitti_376x1248_24it", raft_large, (376, 1248), 24),
                         ("raft_small_sintel_440x1024_32it", raft_small, (440, 1024), 32)]:
    m = fn(weights=None)
    rec(name, count(m, (torch.zeros(1, 3, *hw), torch.zeros(1, 3, *hw)), fn=lambda mm, a, b: mm(a, b, num_flow_updates=it)[-1]),
        f"{hw} input pair, {it} GRU updates; all-pairs correlation counted as matmul")

# ---------- Monodepth2 (Godard et al. 2019): ResNet-18 encoder + depth decoder (reference code), 192x640 ----------
import torchvision
class MD2(nn.Module):
    def __init__(s):
        super().__init__(); r = torchvision.models.resnet18(weights=None); s.r = r
        enc = [64, 64, 128, 256, 512]; dec = [16, 32, 64, 128, 256]; s.up0 = nn.ModuleList(); s.up1 = nn.ModuleList()
        for i in range(4, -1, -1):
            cin = enc[-1] if i == 4 else dec[i + 1]; s.up0.append(nn.Conv2d(cin, dec[i], 3, 1, 1))
            c1 = dec[i] + (enc[i - 1] if i > 0 else 0); s.up1.append(nn.Conv2d(c1, dec[i], 3, 1, 1))
        s.disp = nn.ModuleList([nn.Conv2d(dec[sc], 1, 3, 1, 1) for sc in range(4)])
    def forward(s, x):
        r = s.r; f = []; x = r.relu(r.bn1(r.conv1(x))); f.append(x); x = r.layer1(r.maxpool(x)); f.append(x)
        x = r.layer2(x); f.append(x); x = r.layer3(x); f.append(x); x = r.layer4(x); f.append(x)
        outs = []
        for j, i in enumerate(range(4, -1, -1)):
            x = F.interpolate(F.elu(s.up0[j](x)), scale_factor=2, mode="nearest")
            if i > 0: x = torch.cat([x, f[i - 1]], 1)
            x = F.elu(s.up1[j](x))
            if i < 4: outs.append(torch.sigmoid(s.disp[i](x)))
        return outs
rec("monodepth2_192x640", count(MD2(), torch.zeros(1, 3, 192, 640)), "ResNet-18 encoder + decoder, all 4 disparity scales")

# ---------- FastDepth (Wofk et al. 2019): MobileNet encoder + NNConv5 depthwise decoder + skip add, 224x224 ----------
class FastDepth(nn.Module):
    def __init__(s):
        super().__init__()
        def cbn(i, o, st): return nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.ReLU6())
        def cdw(i, o, st): return nn.Sequential(nn.Conv2d(i, i, 3, st, 1, groups=i, bias=False), nn.ReLU6(), nn.Conv2d(i, o, 1, bias=False), nn.ReLU6())
        s.enc = nn.ModuleList([cbn(3, 32, 2), cdw(32, 64, 1), cdw(64, 128, 2), cdw(128, 128, 1), cdw(128, 256, 2), cdw(256, 256, 1),
                               cdw(256, 512, 2), cdw(512, 512, 1), cdw(512, 512, 1), cdw(512, 512, 1), cdw(512, 512, 1), cdw(512, 512, 1),
                               cdw(512, 1024, 2), cdw(1024, 1024, 1)])
        def dw5(c): return nn.Sequential(nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False), nn.ReLU())
        def pw(i, o): return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.ReLU())
        s.dec = nn.ModuleList([nn.Sequential(dw5(i), pw(i, o)) for i, o in [(1024, 512), (512, 256), (256, 128), (128, 64), (64, 32)]])
        s.last = pw(32, 1)
    def forward(s, x):
        for i, l in enumerate(s.enc):
            x = l(x)
            if i == 1: x1 = x
            elif i == 3: x2 = x
            elif i == 5: x3 = x
        for i, l in enumerate(s.dec, 1):
            x = F.interpolate(l(x), scale_factor=2, mode="nearest")
            if i == 4: x = x + x1
            elif i == 3: x = x + x2
            elif i == 2: x = x + x3
        return s.last(x)
rec("fastdepth_224", count(FastDepth(), torch.zeros(1, 3, 224, 224)), "unpruned MobileNet-NNConv5(depthwise)-skip add; published 0.37 GMAC is after NetAdapt pruning")

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "counts_part1.json"), "w"), indent=1)
