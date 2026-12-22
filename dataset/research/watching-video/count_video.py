"""Count multiply-accumulates (MACs) for the watching-video rows.

Networks are built without weights. fvcore counts one unit per MAC for conv,
linear and matmul; FLOP = 2 x MAC. Recurrent layers (LSTM/GRU) and transformer
blocks are counted with explicit formulas below because fvcore skips aten::lstm;
the transformer formula is checked against fvcore on timm's ViT-B/16 first.

Run with the still-image-networks venv:  python -I count_video.py
Prints one line per network: name, MACs per pass, params.
"""
import math
import warnings

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
RESULTS = {}


def macs(model, *inputs):
    model.eval()
    fca = FlopCountAnalysis(model, inputs)
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return fca.total()


def params(model):
    return sum(p.numel() for p in model.parameters())


def report(name, m, p=None, note=""):
    RESULTS[name] = m
    ps = f"{p/1e6:.2f}M" if p is not None else "-"
    print(f"{name:55s} MACs/pass {m:.4e}  params {ps}  {note}", flush=True)


# ---------------------------------------------------------------- transformers
def vit_macs(tokens, width, depth, mlp, attn="joint", frames=None, extra_tokens=0):
    """MACs of `depth` pre-norm transformer blocks over `tokens` tokens.
    Per block: qkv 3*N*D^2, proj N*D^2, MLP 2*N*D*mlp, attention scores and
    weighted sum 2*N*L*D where L is the number of keys each query attends to.
    attn='joint': L = N. attn='divided' (TimeSformer): temporal attention over
    `frames` keys plus spatial attention over N/frames keys, each with its own
    qkv and projection (the temporal block adds a further D x D linear)."""
    N = tokens + extra_tokens
    D = width
    if attn == "joint":
        per = 4 * N * D * D + 2 * N * D * mlp + 2 * N * N * D
    elif attn == "divided":
        S = tokens // frames
        temporal = 4 * N * D * D + 2 * N * frames * D + N * D * D  # qkv+proj, attn, temporal fc
        spatial = 4 * N * D * D + 2 * N * S * D
        per = temporal + spatial + 2 * N * D * mlp
    return depth * per


def check_vit_formula():
    import timm
    m = timm.create_model("vit_base_patch16_224", pretrained=False)
    fv = macs(m, torch.zeros(1, 3, 224, 224))
    # patch embed: 196 tokens * 768 * (16*16*3); head 768*1000
    form = vit_macs(196, 768, 12, 3072, extra_tokens=1) + 196 * 768 * 768 + 768 * 1000
    print(f"ViT-B/16 check: fvcore {fv:.4e}  formula {form:.4e}  ratio {form/fv:.4f}")


# ---------------------------------------------------------------- recurrent
def lstm_macs(T, n_in, hidden, bidirectional=True):
    return T * 4 * hidden * (n_in + hidden) * (2 if bidirectional else 1)


def gru_macs(T, n_in, hidden, bidirectional=True):
    return T * 3 * hidden * (n_in + hidden) * (2 if bidirectional else 1)


# ---------------------------------------------------------------- CNN-M-2048 (two-stream, 2014)
def cnn_m_2048(in_ch):
    # Chatfield et al. (2014) CNN-M layout as drawn in Simonyan & Zisserman (2014) Fig. 1:
    # conv1 7x7x96 s2, pool 3x3 s2; conv2 5x5x256 s2, pool; conv3-5 3x3x512 s1; pool; fc6 4096; fc7 2048
    return nn.Sequential(
        nn.Conv2d(in_ch, 96, 7, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Conv2d(96, 256, 5, 2, 1), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(),
        nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(),
        nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Flatten(), nn.LazyLinear(4096), nn.ReLU(), nn.Linear(4096, 2048), nn.ReLU(),
        nn.Linear(2048, 101))


# ---------------------------------------------------------------- C3D (2015)
class C3D(nn.Module):
    def __init__(self, n_cls=487, last_temporal_pool=True):
        super().__init__()
        c = lambda i, o: nn.Conv3d(i, o, 3, padding=1)
        self.f = nn.Sequential(
            c(3, 64), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            c(64, 128), nn.ReLU(), nn.MaxPool3d(2),
            c(128, 256), nn.ReLU(), c(256, 256), nn.ReLU(), nn.MaxPool3d(2),
            c(256, 512), nn.ReLU(), c(512, 512), nn.ReLU(), nn.MaxPool3d(2),
            c(512, 512), nn.ReLU(), c(512, 512), nn.ReLU(),
            nn.MaxPool3d((2 if last_temporal_pool else 1, 2, 2), padding=(0, 1, 1)))
        self.fc = nn.Sequential(nn.Flatten(), nn.LazyLinear(4096), nn.ReLU(),
                                nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, n_cls))

    def forward(self, x):
        return self.fc(self.f(x))


# ---------------------------------------------------------------- I3D (2017)
def same_pad_conv(i, o, k, s=1):
    k = (k,) * 3 if isinstance(k, int) else k
    s = (s,) * 3 if isinstance(s, int) else s
    return nn.Sequential(nn.Conv3d(i, o, k, s, padding=tuple(x // 2 for x in k), bias=False),
                         nn.BatchNorm3d(o), nn.ReLU())


class Mixed(nn.Module):
    def __init__(self, i, c):  # c = (b0, b1a, b1b, b2a, b2b, b3)
        super().__init__()
        self.b0 = same_pad_conv(i, c[0], 1)
        self.b1 = nn.Sequential(same_pad_conv(i, c[1], 1), same_pad_conv(c[1], c[2], 3))
        self.b2 = nn.Sequential(same_pad_conv(i, c[3], 1), same_pad_conv(c[3], c[4], 3))
        self.b3 = nn.Sequential(nn.MaxPool3d(3, 1, 1), same_pad_conv(i, c[5], 1))

    def forward(self, x):
        return torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x)], 1)


class I3D(nn.Module):
    """Inflated Inception-v1 as in Carreira & Zisserman (2017) Fig. 3."""
    def __init__(self, in_ch=3, n_cls=400):
        super().__init__()
        self.f = nn.Sequential(
            same_pad_conv(in_ch, 64, 7, 2), nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
            same_pad_conv(64, 64, 1), same_pad_conv(64, 192, 3),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
            Mixed(192, (64, 96, 128, 16, 32, 32)), Mixed(256, (128, 128, 192, 32, 96, 64)),
            nn.MaxPool3d(3, 2, 1),
            Mixed(480, (192, 96, 208, 16, 48, 64)), Mixed(512, (160, 112, 224, 24, 64, 64)),
            Mixed(512, (128, 128, 256, 24, 64, 64)), Mixed(512, (112, 144, 288, 32, 64, 64)),
            Mixed(528, (256, 160, 320, 32, 128, 128)),
            nn.MaxPool3d(2, 2),
            Mixed(832, (256, 160, 320, 32, 128, 128)), Mixed(832, (384, 192, 384, 48, 128, 128)),
            nn.AdaptiveAvgPool3d((None, 1, 1)))
        self.logits = nn.Conv3d(1024, n_cls, 1)

    def forward(self, x):
        return self.logits(self.f(x)).mean(2)


# ---------------------------------------------------------------- 3D ResNe(X)t (Hara et al.; Kopuklu 2019)
class Bottleneck3D(nn.Module):
    def __init__(self, i, width, stride, card):
        super().__init__()
        o = width * 2
        self.c1 = nn.Conv3d(i, width, 1, bias=False)
        self.c2 = nn.Conv3d(width, width, 3, stride, 1, groups=card, bias=False)
        self.c3 = nn.Conv3d(width, o, 1, bias=False)
        self.ds = nn.Conv3d(i, o, 1, stride, bias=False) if (stride != 1 or i != o) else None

    def forward(self, x):
        y = self.c3(torch.relu(self.c2(torch.relu(self.c1(x)))))
        return torch.relu(y + (self.ds(x) if self.ds is not None else x))


class Basic3D(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv3d(i, o, 3, stride, 1, bias=False)
        self.c2 = nn.Conv3d(o, o, 3, 1, 1, bias=False)
        self.ds = nn.Conv3d(i, o, 1, stride, bias=False) if (stride != 1 or i != o) else None

    def forward(self, x):
        y = self.c2(torch.relu(self.c1(x)))
        return torch.relu(y + (self.ds(x) if self.ds is not None else x))


def resnext101_3d(in_ch=3, n_cls=25):
    layers, widths, card = [3, 4, 23, 3], [128, 256, 512, 1024], 32
    mods = [nn.Conv3d(in_ch, 64, (3, 7, 7), (1, 2, 2), (1, 3, 3), bias=False), nn.ReLU(),
            nn.MaxPool3d(3, 2, 1)]
    i = 64
    for li, (n, w) in enumerate(zip(layers, widths)):
        for b in range(n):
            mods.append(Bottleneck3D(i, w, (2 if (li > 0 and b == 0) else 1), card))
            i = w * 2
    mods += [nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(i, n_cls)]
    return nn.Sequential(*mods)


def resnet10_3d(in_ch=1, n_cls=2, maxpool=False):
    widths = [16, 32, 64, 128]
    mods = [nn.Conv3d(in_ch, 16, (3, 7, 7), (1, 2, 2), (1, 3, 3), bias=False), nn.ReLU()]
    if maxpool:
        mods.append(nn.MaxPool3d(3, 2, 1))
    i = 16
    for li, w in enumerate(widths):
        mods.append(Basic3D(i, w, 2 if li > 0 else 1))
        i = w
    mods += [nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(i, n_cls)]
    return nn.Sequential(*mods)


# ---------------------------------------------------------------- LipNet (2016) and V2P (2018) conv stacks
class LipNetConv(nn.Module):
    """Conv stack with the tensor sizes printed in Assael et al. (2016) Table 3:
    50x100 -> conv1 (stride 2) 25x50 -> pool 12x25 -> conv2 12x25 -> pool 6x12 -> conv3 6x12 -> pool 3x6."""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv3d(3, 32, (3, 5, 5), (1, 2, 2), (1, 2, 2)), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, (3, 5, 5), 1, (1, 2, 2)), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(64, 96, (3, 3, 3), 1, 1), nn.ReLU(), nn.MaxPool3d((1, 2, 2)))

    def forward(self, x):
        return self.f(x)


class V2PConv(nn.Module):
    """Shillingford et al. (2018) Table 5; no spatial padding, temporal padding kept."""
    def __init__(self):
        super().__init__()
        c = lambda i, o, s=1: nn.Conv3d(i, o, 3, (1, s, s), (1, 0, 0))
        self.f = nn.Sequential(
            c(3, 64, 2), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            c(64, 128), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            c(128, 256), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            c(256, 512), nn.ReLU(), c(512, 512), nn.ReLU(), nn.MaxPool3d((1, 2, 2), 1))

    def forward(self, x):
        return self.f(x)


# ---------------------------------------------------------------- WAS ConvNet (Chung et al. 2017), estimated strides
def was_convnet():
    # Fig. 2: 5 grey frames 120x120 early-fused; conv1 3x3 96, conv2 3x3 256, conv3-5 3x3 512, fc6 512.
    # Strides are not printed; VGG-M strides assumed (conv1 s2 + pool s2, conv2 s2 + pool s2, pool5 s2).
    return nn.Sequential(
        nn.Conv2d(5, 96, 3, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Conv2d(96, 256, 3, 2, 1), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(),
        nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Flatten(), nn.LazyLinear(512))


# ---------------------------------------------------------------- TrackNet (2019)
def tracknet(in_ch=9):
    c = lambda i, o: [nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(), nn.BatchNorm2d(o)]
    L = []
    L += c(in_ch, 64) + c(64, 64) + [nn.MaxPool2d(2)]
    L += c(64, 128) + c(128, 128) + [nn.MaxPool2d(2)]
    L += c(128, 256) + c(256, 256) + c(256, 256) + [nn.MaxPool2d(2)]
    L += c(256, 512) + c(512, 512) + c(512, 512) + [nn.Upsample(scale_factor=2)]
    L += c(512, 512) + c(512, 512) + c(512, 512) + [nn.Upsample(scale_factor=2)]
    L += c(512, 128) + c(128, 128) + [nn.Upsample(scale_factor=2)]
    L += c(128, 64) + c(64, 64) + c(64, 256)
    return nn.Sequential(*L)


# ---------------------------------------------------------------- GaitSet (2019)
class GaitSet(nn.Module):
    """Chao et al. (2019) Fig. 2: frame-level CNN on 64x44 silhouettes, set pooling (max),
    MGP branch, HPM with 31 bins x 2 mapped 128->256 by separate FC layers."""
    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(nn.Conv2d(1, 32, 5, 1, 2), nn.LeakyReLU(), nn.Conv2d(32, 32, 3, 1, 1),
                                nn.LeakyReLU(), nn.MaxPool2d(2))
        self.s2 = nn.Sequential(nn.Conv2d(32, 64, 3, 1, 1), nn.LeakyReLU(), nn.Conv2d(64, 64, 3, 1, 1),
                                nn.LeakyReLU(), nn.MaxPool2d(2))
        self.s3 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1), nn.LeakyReLU(), nn.Conv2d(128, 128, 3, 1, 1),
                                nn.LeakyReLU())
        self.g1 = nn.Sequential(nn.Conv2d(32, 64, 3, 1, 1), nn.LeakyReLU(), nn.Conv2d(64, 64, 3, 1, 1),
                                nn.LeakyReLU(), nn.MaxPool2d(2))
        self.g2 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1), nn.LeakyReLU(), nn.Conv2d(128, 128, 3, 1, 1),
                                nn.LeakyReLU())
        self.fc = nn.Parameter(torch.zeros(62, 128, 256))

    def forward(self, x):  # x: frames x 1 x 64 x 44
        a = self.s1(x)
        g = a.max(0, keepdim=True)[0]
        b = self.s2(a)
        g = self.g1(g) + b.max(0, keepdim=True)[0]
        c = self.s3(b)
        g = self.g2(g) + c.max(0, keepdim=True)[0]
        f = c.max(0, keepdim=True)[0]
        feats = []
        for t in (g, f):
            for s in (1, 2, 4, 8, 16):
                z = t.view(1, 128, s, -1)
                feats.append(z.mean(3) + z.max(3)[0])
        feat = torch.cat(feats, 2).permute(2, 0, 1)  # 62 x 1 x 128
        return feat.matmul(self.fc)


# ---------------------------------------------------------------- MTCNN P-Net (for the DFDC winner's face detector)
def pnet():
    return nn.Sequential(nn.Conv2d(3, 10, 3), nn.PReLU(10), nn.MaxPool2d(2, 2, ceil_mode=True),
                         nn.Conv2d(10, 16, 3), nn.PReLU(16), nn.Conv2d(16, 32, 3), nn.PReLU(32),
                         nn.Conv2d(32, 6, 1))


def main():
    check_vit_formula()

    # Two-stream (2014): spatial (RGB) and temporal (2L=20 flow channels) nets at 224x224
    for ch, nm in ((3, "CNN-M-2048 spatial 224"), (20, "CNN-M-2048 temporal 224 (20ch)")):
        m = cnn_m_2048(ch); x = torch.zeros(1, ch, 224, 224); m(x)
        report(nm, macs(m, x), params(m))

    # C3D 16x112x112
    m = C3D(); x = torch.zeros(1, 3, 16, 112, 112); m(x)
    report("C3D 16x112x112 (to fc8, 487 classes)", macs(m, x), params(m))
    m = C3D(25, last_temporal_pool=False); x = torch.zeros(1, 3, 8, 112, 112); m(x)
    report("C3D 8x112x112 no last temporal pool (R3DCNN)", macs(m, x), params(m))

    # I3D
    for T, ch, nm in ((250, 3, "I3D RGB 250x224x224"), (250, 2, "I3D flow 250x224x224"),
                      (64, 3, "I3D RGB 64x224x224")):
        m = I3D(ch); x = torch.zeros(1, ch, T, 224, 224)
        report(nm, macs(m, x), params(m))
    m = I3D(3, 2000); x = torch.zeros(1, 3, 64, 224, 224)
    report("I3D RGB 64x224x224 (2000 classes, WLASL)", macs(m, x), params(m))

    # pytorchvideo: SlowFast R50 and X3D
    from pytorchvideo.models import slowfast as pvsf, x3d as pvx3d
    m = pvsf.create_slowfast(model_depth=50, model_num_class=400)
    xs = [torch.zeros(1, 3, 8, 256, 256), torch.zeros(1, 3, 32, 256, 256)]
    report("SlowFast 8x8 R50 at 256 (one view)", macs(m, xs), params(m))
    # X3D variants per pytorchvideo hub configs (input_clip_length, crop, depth_factor, ...)
    cfgs = {"XS": dict(T=4, S=160, depth_factor=2.2), "S": dict(T=13, S=160, depth_factor=2.2),
            "M": dict(T=16, S=224, depth_factor=2.2), "L": dict(T=16, S=312, depth_factor=5.0)}
    for k, c in cfgs.items():
        m = pvx3d.create_x3d(input_clip_length=c["T"], input_crop_size=c["S"], depth_factor=c["depth_factor"],
                             model_num_class=400)
        x = torch.zeros(1, 3, c["T"], c["S"], c["S"])
        report(f"X3D-{k} {c['T']}x{c['S']} (center crop, one clip)", macs(m, x), params(m))
        # 3-crop testing uses 128*gamma_s crops, i.e. S*8/7
        S3 = int(round(c["S"] * 8 / 7))
        m3 = pvx3d.create_x3d(input_clip_length=c["T"], input_crop_size=S3, depth_factor=c["depth_factor"],
                              model_num_class=400)
        x = torch.zeros(1, 3, c["T"], S3, S3)
        report(f"X3D-{k} {c['T']}x{S3} (3-crop view size)", macs(m3, x), params(m3))

    # Transformers (formula; per-view)
    # VideoMAE: 16 frames, tubelet 2x16x16 at 224 -> 8*14*14 = 1568 tokens; cube embedding 1568*D*(2*16*16*3)
    for nm, D, L, F in (("B", 768, 12, 3072), ("L", 1024, 24, 4096), ("H", 1280, 32, 5120)):
        N = 1568
        m = vit_macs(N, D, L, F) + N * D * 1536 + D * 400
        report(f"VideoMAE ViT-{nm} 16x224 (one view)", m)
    # TimeSformer (divided), ViT-B, 8 frames x 196 patches at 224
    N = 8 * 196
    m = vit_macs(N, 768, 12, 3072, attn="divided", frames=8, extra_tokens=0) + N * 768 * 768 + 768 * 400
    report("TimeSformer ViT-B 8x224 divided (one view)", m)
    # InternVideo2-6B: 16 frames, patch 14 at 224 -> 16*256 = 4096 tokens (+cls), width 3200, 48 layers, MLP 12800
    N = 4096
    m = vit_macs(N, 3200, 48, 12800, extra_tokens=1) + N * 3200 * (14 * 14 * 3)
    report("InternVideo2-6B 16x224 (one view, encoder only)", m)

    # LipNet: conv stack + 2 Bi-GRU(256) + linear, 75 frames
    m = LipNetConv(); x = torch.zeros(1, 3, 75, 50, 100)
    conv = macs(m, x)
    rnn = gru_macs(75, 96 * 3 * 6, 256) + gru_macs(75, 512, 256) + 75 * 512 * 28
    report("LipNet conv (75 frames)", conv, params(m))
    report("LipNet total 75 frames", conv + rnn, None, f"(GRUs+linear {rnn:.3e})")

    # V2P per frame (T=1 slice of a long sequence; temporal padding means per-frame cost is T-independent)
    m = V2PConv(); x = torch.zeros(1, 3, 25, 128, 128)
    conv = macs(m, x) / 25
    rnn = (lstm_macs(1, 2048, 768) + 2 * lstm_macs(1, 1536, 768)) + 1536 * 768 + 768 * 42
    report("V2P per frame", conv + rnn, params(m), f"(conv {conv:.3e}, lstm+fc {rnn:.3e})")

    # WAS (estimated strides) per frame + 3-layer LSTM(256) encoder
    m = was_convnet(); x = torch.zeros(1, 5, 120, 120); m(x)
    conv = macs(m, x)
    enc = lstm_macs(1, 512, 256, False) + 2 * lstm_macs(1, 256, 256, False)
    report("WAS ConvNet per frame (estimated strides)", conv, params(m), f"(+ encoder LSTM {enc:.3e} per frame)")

    # Gesture: ResNeXt-101 32x112 (RGB), ResNet-10 8x112 (depth, no maxpool)
    m = resnext101_3d(3, 25); x = torch.zeros(1, 3, 32, 112, 112)
    report("ResNeXt-101 3D 32x112x112 RGB", macs(m, x), params(m))
    m = resnext101_3d(1, 25); x = torch.zeros(1, 1, 32, 112, 112)
    report("ResNeXt-101 3D 32x112x112 depth", macs(m, x), params(m))
    m = resnet10_3d(1, 2); x = torch.zeros(1, 1, 8, 112, 112)
    report("ResNet-10 3D 8x112x112 depth (detector)", macs(m, x), params(m))

    # Deepfake: XceptionNet 299 (FF++), EfficientNet-B7 380 (DFDC winner)
    import timm
    m = timm.create_model("legacy_xception", pretrained=False, num_classes=2)
    report("XceptionNet 299", macs(m, torch.zeros(1, 3, 299, 299)), params(m))
    m = timm.create_model("tf_efficientnet_b7", pretrained=False, num_classes=1)
    report("EfficientNet-B7 380", macs(m, torch.zeros(1, 3, 380, 380)), params(m))
    m = timm.create_model("tf_efficientnet_b7", pretrained=False, num_classes=1000)
    report("EfficientNet-B7 600 (check vs 37B in Tan & Le)", macs(m, torch.zeros(1, 3, 600, 600)), params(m))
    # MTCNN P-Net over the image pyramid of a 960x540 frame, min face 20 px, factor 0.709 (facenet_pytorch defaults)
    p = pnet(); tot = 0; h, w = 540, 960; scale = 12 / 20; mn = min(h, w) * scale
    while mn >= 12:
        hs, ws = int(h * scale + 1), int(w * scale + 1)
        tot += macs(p, torch.zeros(1, 3, hs, ws)); scale *= 0.709; mn *= 0.709
    report("MTCNN P-Net pyramid on 960x540", tot, params(p))

    # Sign language proxy: GoogLeNet 224 (torchvision)
    import torchvision
    m = torchvision.models.googlenet(weights=None, aux_logits=False, init_weights=False)
    report("GoogLeNet 224", macs(m, torch.zeros(1, 3, 224, 224)), params(m))

    # TrackNet: 3 frames x RGB = 9 channels at 360x640 (heights rounded to 360 divisible by 8)
    m = tracknet(9)
    report("TrackNet II 9x360x640", macs(m, torch.zeros(1, 9, 360, 640)), params(m))

    # GaitSet on 30 silhouettes 64x44
    m = GaitSet()
    report("GaitSet 30 frames 64x44", macs(m, torch.zeros(30, 1, 64, 44)), params(m))

    # Lipreading front-end used by Ma et al. (Auto-AVSR VSR): 3D stem 5x7x7 then 2D ResNet-18 trunk, 88x88 grey
    rn = torchvision.models.resnet18(weights=None)
    trunk = nn.Sequential(rn.layer1, rn.layer2, rn.layer3, rn.layer4, nn.AdaptiveAvgPool2d(1))
    stem = nn.Sequential(nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3)), nn.ReLU(),
                         nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
    s = macs(stem, torch.zeros(1, 1, 25, 88, 88)) / 25
    t = macs(trunk, torch.zeros(1, 64, 22, 22))
    report("VSR ResNet-18 front-end per frame 88x88", s + t)


if __name__ == "__main__":
    main()
