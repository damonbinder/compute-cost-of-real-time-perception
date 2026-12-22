"""Compute counts for the flying-and-navigating rows.

Networks are built without weights and counted with fvcore on an input of the shape
each system is fed. fvcore reports multiply-accumulates (MACs) for convolution,
transposed convolution, linear and matmul layers; FLOP = 2 x MAC. Normalisation,
activations, pooling and element-wise operations are not counted. Recurrent cells
(LSTM, GRU) are counted by hand as 4 (LSTM) or 3 (GRU) gate matrices applied to
[input, hidden].

Run with the shared venv:
  ../../still-image-networks/.venv/bin/python count_flops.py
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn
import torchvision
from fvcore.nn import FlopCountAnalysis

torch.set_grad_enabled(False)
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "sources")
results = {}


def macs(model, *inputs):
    model.eval()
    fa = FlopCountAnalysis(model, inputs)
    fa.unsupported_ops_warnings(False)
    fa.uncalled_modules_warnings(False)
    return fa.total()


def lstm_macs(n_in, n_hidden):
    return 4 * n_hidden * (n_in + n_hidden)


def gru_macs(n_in, n_hidden):
    return 3 * n_hidden * (n_in + n_hidden)


def record(name, mac, note=""):
    results[name] = (mac, note)
    print(f"{name:55s} {mac:12.4g} MAC {2*mac:12.4g} FLOP  {note}")


# ---------------------------------------------------------------- Giusti et al. 2016
class Giusti(nn.Module):
    # Fig. 5: 3x101x101 -> conv 32@4x4 (98x98) -> pool -> conv 32@4x4 (46) -> pool
    # -> conv 32@4x4 (20) -> pool -> conv 32@4x4 (8) -> pool -> 32x4x4 -> 200 -> 3
    def __init__(self):
        super().__init__()
        L = []
        c = 3
        for _ in range(4):
            L += [nn.Conv2d(c, 32, 4), nn.Tanh(), nn.MaxPool2d(2)]
            c = 32
        self.f = nn.Sequential(*L)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * 4 * 4, 200), nn.Tanh(), nn.Linear(200, 3))

    def forward(self, x):
        return self.fc(self.f(x))


# Fig. 5 map sizes (98, 49, 46, 23, 20, 10, 8, 4) are used as printed; a valid 4x4 convolution
# on 10x10 would give 7x7, so the figure's 8x8 is taken at face value. Counted by hand.
giusti = (98*98*32*3*16 + 46*46*32*32*16 + 20*20*32*32*16 + 8*8*32*32*16 + 32*4*4*200 + 200*3)
record("Giusti 2016 trail DNN 3x101x101 (Fig. 5 sizes)", giusti)


# ---------------------------------------------------------------- DroNet family (resnet8)
class ResNet8(nn.Module):
    """rpg_public_dronet cnn_models.resnet8; keras 'same' padding.
    pool=3 for DroNet / Deep Drone Racing (3x3 s2 valid), pool=2 for PULP-DroNet."""

    def __init__(self, cin, h, w, nout=1, heads=2, pool=3, width=(32, 32, 64, 128)):
        super().__init__()
        c0, c1, c2, c3 = width
        self.conv1 = nn.Conv2d(cin, c0, 5, 2, 2)
        self.pool = nn.MaxPool2d(pool, 2)
        blocks = []
        cin_b = c0
        for c in (c1, c2, c3):
            blocks.append(nn.ModuleList([nn.Conv2d(cin_b, c, 3, 2, 1), nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(cin_b, c, 1, 2, 0)]))
            cin_b = c
        self.blocks = nn.ModuleList(blocks)
        with torch.no_grad():
            n = self._feat(torch.zeros(1, cin, h, w)).numel()
        self.heads = nn.ModuleList([nn.Linear(n, nout) for _ in range(heads)])

    def _feat(self, x):
        x = self.pool(self.conv1(x))
        for a, b, s in self.blocks:
            x = b(torch.relu(a(x))) + s(x)
        return x

    def forward(self, x):
        f = self._feat(x).flatten(1)
        return [h(f) for h in self.heads]


record("DroNet 200x200x1", macs(ResNet8(1, 200, 200), torch.zeros(1, 1, 200, 200)))
record("PULP-DroNet 200x200x1 (2x2 pool)", macs(ResNet8(1, 200, 200, pool=2), torch.zeros(1, 1, 200, 200)))
record("Deep Drone Racing 200x300x3 (3 outputs)", macs(ResNet8(3, 200, 300, nout=3, heads=1), torch.zeros(1, 3, 200, 300)))

# ---------------------------------------------------------------- TrailNet 2017
tn = torchvision.models.resnet18(weights=None)
tn.fc = nn.Linear(512, 6)  # two 3-way heads
record("TrailNet ResNet-18 3x180x320", macs(tn, torch.zeros(1, 3, 180, 320)))

# ---------------------------------------------------------------- Gandhi et al. 2017 (AlexNet, 3 crops)
ax = torchvision.models.alexnet(weights=None)
ax.classifier[6] = nn.Linear(4096, 2)
m_ax = macs(ax, torch.zeros(1, 3, 227, 227))
record("Gandhi 2017 AlexNet (torchvision) one crop 227", m_ax)
record("Gandhi 2017 three crops per decision", 3 * m_ax)


# ---------------------------------------------------------------- MonoRace GateNet 2025
class DoubleConv(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a, b, 3, 1, 1), nn.ReLU(), nn.Conv2d(b, b, 3, 1, 1), nn.ReLU())


class GateNet(nn.Module):
    # inc-64/f, down1-128/f, down2-256/f, down3-512/f, down4-512/f;
    # up1-256/f, up2-128/f, up3-64/f, up4-64/f; transposed conv then ADD skip; outc 1x1 -> 1
    def __init__(self, cin=3, f=4):
        super().__init__()
        e = [64 // f, 128 // f, 256 // f, 512 // f, 512 // f]
        d = [256 // f, 128 // f, 64 // f, 64 // f]
        self.inc = DoubleConv(cin, e[0])
        self.downs = nn.ModuleList([DoubleConv(e[i], e[i + 1]) for i in range(4)])
        skips = [e[3], e[2], e[1], e[0]]
        ups, convs = [], []
        c = e[4]
        for s, out in zip(skips, d):
            ups.append(nn.ConvTranspose2d(c, s, 2, 2))
            convs.append(DoubleConv(s, out))
            c = out
        self.ups, self.convs = nn.ModuleList(ups), nn.ModuleList(convs)
        self.outc = nn.Conv2d(d[-1], 1, 1)

    def forward(self, x):
        xs = [self.inc(x)]
        for dn in self.downs:
            xs.append(dn(nn.functional.max_pool2d(xs[-1], 2)))
        y = xs[-1]
        for up, cv, s in zip(self.ups, self.convs, reversed(xs[:-1])):
            y = cv(up(y) + s)
        return self.outc(y)


record("MonoRace GateNet f=4 3x384x384", macs(GateNet(3, 4), torch.zeros(1, 3, 384, 384)))
record("MonoRace GateNet f=4 1x384x384 (if greyscale)", macs(GateNet(1, 4), torch.zeros(1, 1, 384, 384)))
# G&CNet: 3 hidden layers of 64 on the state input (paper Table 1, 'only 3x64 neurons').
# Input size not restated here; taken as 24 (estimate), outputs 4 motor commands.
gcn = 24 * 64 + 64 * 64 + 64 * 64 + 64 * 4
record("MonoRace G&CNet 24-64-64-64-4 (input size estimated)", gcn)


# ---------------------------------------------------------------- Swift gate detector (two readings)
class SwiftUNet(nn.Module):
    """Six-level U-Net, filters (8,16,16,16,16,16), kernels (3,3,3,5,7,7), final 12-filter layer,
    1-channel 384x384 input. One convolution per level per side (assumption).
    downsample=True: halve resolution between levels, mirrored decoder with skip concat.
    downsample=False: constant resolution throughout (as AlphaPilot's detector is described)."""

    def __init__(self, downsample=True):
        super().__init__()
        self.ds = downsample
        F = [8, 16, 16, 16, 16, 16]
        K = [3, 3, 3, 5, 7, 7]
        self.enc = nn.ModuleList()
        c = 1
        for f, k in zip(F, K):
            self.enc.append(nn.Conv2d(c, f, k, 1, k // 2))
            c = f
        self.dec = nn.ModuleList()
        for i in range(4, -1, -1):  # levels 5..1 receive upsampled + skip
            self.dec.append(nn.Conv2d(c + F[i], F[i], K[i], 1, K[i] // 2))
            c = F[i]
        self.final = nn.Conv2d(c, 12, 3, 1, 1)

    def forward(self, x):
        skips = []
        for i, cv in enumerate(self.enc):
            if i > 0 and self.ds:
                x = nn.functional.max_pool2d(x, 2)
            x = torch.relu(cv(x))
            skips.append(x)
        for j, cv in enumerate(self.dec):
            s = skips[4 - j]
            if self.ds:
                x = nn.functional.interpolate(x, size=s.shape[-2:])
            x = torch.relu(cv(torch.cat([x, s], 1)))
        return self.final(x)


record("Swift U-Net, halving resolution per level", macs(SwiftUNet(True), torch.zeros(1, 1, 384, 384)))
record("Swift U-Net, constant resolution", macs(SwiftUNet(False), torch.zeros(1, 1, 384, 384)))
record("Swift policy MLP 31-128-128-4", 31 * 128 + 128 * 128 + 128 * 4)

# ---------------------------------------------------------------- Learning high-speed flight in the wild 2021
mb1 = torchvision.models.mobilenet_v2  # placeholder to keep import order clear


class MobileNetV1(nn.Module):
    # Keras applications MobileNet (alpha=1), include_top=False
    cfg = [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)] + [(512, 1)] * 5 + [(1024, 2), (1024, 1)]

    def __init__(self, cin=3):
        super().__init__()
        L = [nn.Conv2d(cin, 32, 3, 2, 1), nn.ReLU()]
        c = 32
        for out, s in self.cfg:
            L += [nn.Conv2d(c, c, 3, s, 1, groups=c), nn.ReLU(), nn.Conv2d(c, out, 1), nn.ReLU()]
            c = out
        self.f = nn.Sequential(*L)

    def forward(self, x):
        return self.f(x)


m_mb1 = macs(MobileNetV1(3), torch.zeros(1, 3, 224, 224))
record("Wild 2021 code: MobileNet v1 3x224x224 backbone", m_mb1)
# heads from nets.py: resize_op Conv1D 1024->128 over 7x7=49 positions; img_mergenet on a
# 1-step sequence of 49*128 features; state branch and plan module are small.
head = 49 * 1024 * 128 + (49 * 128) * 128 * 2 + 128 * 64 * 2 + 64 * 64 * 2 + 64 * 32 * 2 + 32 * 3 * 3
state = 64 * 30 + 64 * 32 * 2 + 32 * 32 * 2 * 2 + 32 * 3 * 3  # input size of state branch estimated (30)
plan = 3 * (64 * 64 + 64 * 128 + 128 * 128 + 128 * 31)
record("Wild 2021 code: heads (resize, merge, state, plan)", head + state + plan)
mv3 = torchvision.models.mobilenet_v3_large(weights=None)
record("Wild 2021 paper: MobileNet-V3 Large features 3x480x640", macs(mv3.features, torch.zeros(1, 3, 480, 640)))

# ---------------------------------------------------------------- Zhang et al. 2024/25 differentiable physics
class DiffPhys(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(1, 32, 2), nn.LeakyReLU(), nn.Conv2d(32, 64, 3), nn.LeakyReLU(), nn.Conv2d(64, 128, 3), nn.LeakyReLU())
        self.p = nn.Linear(128 * 7 * 11, 192)

    def forward(self, x):
        return self.p(self.c(x).flatten(1))


dp = macs(DiffPhys(), torch.zeros(1, 1, 12, 16))
dp_other = 10 * 192 + gru_macs(192, 192) + 192 * 6  # state projection (10 inputs, estimate), GRU cell, output head
record("DiffPhys CNN on 1x12x16 depth (no padding assumed)", dp)
record("DiffPhys state projection + GRU(192) + head", dp_other)


# ---------------------------------------------------------------- Banino et al. 2018 grid cell agent
class BaninoCNN(nn.Module):
    def __init__(self, s):
        super().__init__()
        L, c = [], 3
        for f in (16, 32, 64, 128):
            L += [nn.Conv2d(c, f, 5, 2, 2), nn.ReLU()]
            c = f
        self.f = nn.Sequential(*L)
        n = self.f(torch.zeros(1, 3, s, s)).numel()
        self.fc = nn.Linear(n, 256)

    def forward(self, x):
        return self.fc(self.f(x).flatten(1))


for s in (84, 64):
    cnn = macs(BaninoCNN(s), torch.zeros(1, 3, s, s))
    # two CNNs (vision module and actor-critic, weights not shared)
    # vision module linear readouts to place (256) and head-direction (12) cells
    readout = 256 * 256 + 256 * 12
    # grid LSTM 128 units; inputs u, v, sin, cos of angular velocity (4) + 256 place + 12 hd
    grid = lstm_macs(4 + 256 + 12, 128) + 128 * 512  # linear 'grid code' layer of 512 units
    # policy LSTM 256 units; input = 256 CNN embedding + reward + prev action (6) + grid code 512 + goal code 512
    policy = lstm_macs(256 + 1 + 6 + 512 + 512, 256) + 256 * 7
    record(f"Banino grid cell agent, {s}x{s} input, per step", 2 * cnn + readout + grid + policy,
           f"CNN alone {cnn:.3g} MAC")

# ---------------------------------------------------------------- Habitat agents
def load_habitat_resnet():
    spec = importlib.util.spec_from_file_location("habitat_resnet", os.path.join(SRC, "habitat", "resnet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hr = load_habitat_resnet()


class HabitatEncoder(nn.Module):
    """ResNetEncoder from habitat-baselines resnet_policy.py: optional 2x2 avg-pool,
    backbone, 3x3 compression conv to 2048/(h*w) channels, then fc -> hidden."""

    def __init__(self, backbone, cin, h, w, avgpool=True, hidden=512):
        super().__init__()
        self.avg = avgpool
        self.b = backbone
        hh, ww = (h // 2, w // 2) if avgpool else (h, w)
        fh, fw = -(-hh // 32), -(-ww // 32)
        nc = int(round(2048 / (fh * fw)))
        self.comp = nn.Conv2d(backbone.final_channels, nc, 3, 1, 1, bias=False)
        self.fc = nn.Linear(nc * fh * fw, hidden)

    def forward(self, x):
        if self.avg:
            x = nn.functional.avg_pool2d(x, 2)
        return self.fc(self.comp(self.b(x)).flatten(1))


# DD-PPO PointNav (Wijmans et al. 2020): 256x256 input, avg-pool, half-width backbones
dd_depth = macs(HabitatEncoder(hr.resnet50(1, 32, 16), 1, 256, 256), torch.zeros(1, 1, 256, 256))
record("DD-PPO depth ResNet50 (half width) encoder", dd_depth)
dd_rgb = macs(HabitatEncoder(hr.se_resneXt50(3, 32, 16), 3, 256, 256), torch.zeros(1, 3, 256, 256))
record("DD-PPO RGB SE-ResNeXt50 (half width) encoder", dd_rgb)
dd_lstm = lstm_macs(512 + 32 + 32, 512) + lstm_macs(512, 512) + 512 * 5
record("DD-PPO 2-layer LSTM 512 + heads", dd_lstm)

# PIRLNav (Ramrakhya et al. 2023): RGB 256x256, resnet50 baseplanes 32, no avgpool, GRU 2x2048
pir = macs(HabitatEncoder(hr.resnet50(3, 32, 16), 3, 256, 256, avgpool=False, hidden=2048), torch.zeros(1, 3, 256, 256))
record("PIRLNav ResNet50 (baseplanes 32) 3x256x256 encoder", pir)
pir_rnn = gru_macs(2048 + 32 * 4, 2048) + gru_macs(2048, 2048) + 2048 * 7
record("PIRLNav 2-layer GRU 2048 + heads", pir_rnn)

# Habitat-Web ObjectNav (Ramrakhya et al. 2022): RGBD 480x640, 2x2 avg-pool;
# RGB ResNet18 (habitat, baseplanes 32), depth ResNet50 (DD-PPO), RedNet on RGB-D, GRU 2x512
hw_rgb = macs(HabitatEncoder(hr.resnet18(3, 32, 16), 3, 480, 640), torch.zeros(1, 3, 480, 640))
hw_d = macs(HabitatEncoder(hr.resnet50(1, 32, 16), 1, 480, 640), torch.zeros(1, 1, 480, 640))
record("Habitat-Web RGB ResNet18 encoder 480x640 (pooled)", hw_rgb)
record("Habitat-Web depth ResNet50 encoder 480x640 (pooled)", hw_d)


class TransBasicBlock(nn.Module):
    def __init__(self, a, b, stride=1, upsample=None):
        super().__init__()
        self.c1 = nn.Conv2d(a, a, 3, 1, 1, bias=False)
        if upsample is not None and stride != 1:
            self.c2 = nn.ConvTranspose2d(a, b, 3, stride, 1, output_padding=1, bias=False)
        else:
            self.c2 = nn.Conv2d(a, b, 3, stride, 1, bias=False)
        self.up = upsample

    def forward(self, x):
        r = self.up(x) if self.up is not None else x
        return torch.relu(self.c2(torch.relu(self.c1(x))) + r)


class RedNet(nn.Module):
    """Re-implementation of RedNet_model.py (Jiang et al. 2018): two ResNet-50 encoders
    (RGB and depth, fused by addition), transposed-residual decoder, 40 classes."""

    def __init__(self, ncls=40):
        super().__init__()
        r = torchvision.models.resnet50(weights=None)
        d = torchvision.models.resnet50(weights=None)
        d.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.r, self.d = r, d
        self.inplanes = 512
        self.deconv1 = self._mt(256, 6, 2)
        self.deconv2 = self._mt(128, 4, 2)
        self.deconv3 = self._mt(64, 3, 2)
        self.deconv4 = self._mt(64, 3, 2)
        self.ag = nn.ModuleList([nn.Conv2d(i, o, 1, bias=False) for i, o in [(64, 64), (256, 64), (512, 128), (1024, 256), (2048, 512)]])
        self.inplanes = 64
        self.final_conv = self._mt(64, 3, 1)
        self.final_deconv = nn.ConvTranspose2d(64, ncls, 2, 2)

    def _mt(self, planes, blocks, stride):
        up = None
        if stride != 1:
            up = nn.ConvTranspose2d(self.inplanes, planes, 2, stride, bias=False)
        elif self.inplanes != planes:
            up = nn.Conv2d(self.inplanes, planes, 1, bias=False)
        L = [TransBasicBlock(self.inplanes, self.inplanes) for _ in range(1, blocks)]
        L.append(TransBasicBlock(self.inplanes, planes, stride, up))
        self.inplanes = planes
        return nn.Sequential(*L)

    def forward(self, rgb, dep):
        r, d = self.r, self.d
        x = torch.relu(r.conv1(rgb)); y = torch.relu(d.conv1(dep)); f0 = x + y
        x = r.maxpool(f0); y = d.maxpool(y)
        x = r.layer1(x); y = d.layer1(y); f1 = x + y
        x = r.layer2(f1); y = d.layer2(y); f2 = x + y
        x = r.layer3(f2); y = d.layer3(y); f3 = x + y
        x = r.layer4(f3); y = d.layer4(y); f4 = x + y
        x = self.deconv1(self.ag[4](f4)) + self.ag[3](f3)
        x = self.deconv2(x) + self.ag[2](f2)
        x = self.deconv3(x) + self.ag[1](f1)
        x = self.deconv4(x) + self.ag[0](f0)
        return self.final_deconv(self.final_conv(x))


rn = macs(RedNet(), torch.zeros(1, 3, 480, 640), torch.zeros(1, 1, 480, 640))
record("Habitat-Web RedNet RGB-D 480x640", rn)
hw_rnn = gru_macs(512 + 512 + 32 * 3 + 1, 512) + gru_macs(512, 512) + 512 * 7
record("Habitat-Web 2-layer GRU 512 + heads (input size approx.)", hw_rnn)
record("Habitat-Web ObjectNav total per step", hw_rgb + hw_d + rn + hw_rnn)

# ---------------------------------------------------------------- Zhu et al. 2017 target-driven navigation
r50 = torchvision.models.resnet50(weights=None)
r50.fc = nn.Identity()
z_r = macs(r50, torch.zeros(1, 3, 224, 224))
record("Zhu 2017 ResNet-50 224x224 (one new frame per step)", z_r)
# siamese fc: 4 stacked 2048-d features -> 512, for observation (target embedding computed once);
# fusion 1024 -> 512; scene-specific 512 -> 512 -> (4 policy + 1 value)
z_fc = 8192 * 512 + 1024 * 512 + 512 * 512 + 512 * 5
record("Zhu 2017 fully connected layers per step", z_fc)

# ---------------------------------------------------------------- PoseNet 2015
gn = torchvision.models.googlenet(weights=None, aux_logits=False, init_weights=False)
gn.fc = nn.Linear(1024, 7)
record("PoseNet GoogLeNet 224x224 (single crop)", macs(gn, torch.zeros(1, 3, 224, 224)))


# ---------------------------------------------------------------- DeepVO 2017
class DeepVO(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = [(6, 64, 7, 2, 3), (64, 128, 5, 2, 2), (128, 256, 5, 2, 2), (256, 256, 3, 1, 1), (256, 512, 3, 2, 1),
               (512, 512, 3, 1, 1), (512, 512, 3, 2, 1), (512, 512, 3, 1, 1), (512, 1024, 3, 2, 1)]
        self.f = nn.Sequential(*[nn.Conv2d(a, b, k, s, p) for a, b, k, s, p in cfg])

    def forward(self, x):
        return self.f(x)


dvo = macs(DeepVO(), torch.zeros(1, 6, 384, 1280))
n_feat = 1024 * 6 * 20
dvo_rnn = lstm_macs(n_feat, 1000) + lstm_macs(1000, 1000) + 1000 * 6
record("DeepVO CNN on stacked pair 6x384x1280", dvo)
record("DeepVO 2-layer LSTM 1000 + pose head", dvo_rnn)

if __name__ == "__main__":
    import json
    with open(os.path.join(HERE, "count_flops_output.json"), "w") as fh:
        json.dump({k: {"mac": v[0], "flop": 2 * v[0], "note": v[1]} for k, v in results.items()}, fh, indent=1)
