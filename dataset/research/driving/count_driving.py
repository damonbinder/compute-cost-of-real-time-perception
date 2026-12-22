"""Multiply-accumulate counts for the driving rows.

FLOP = 2 x MAC. Counted: convolutions, transposed convolutions, linear layers, GRU
cells, and attention matrix products. Not counted: normalisation, activations,
pooling, upsampling, element-wise sums. Networks are built without weights.

Run: <venv>/bin/python -I count_driving.py
"""
import math
import torch
import torch.nn as nn
import torchvision
import timm

torch.set_grad_enabled(False)


# ---------------------------------------------------------------- hook counter
class MacCounter:
    def __init__(self, model):
        self.total = 0
        self.handles = []
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.GRUCell)):
                self.handles.append(m.register_forward_hook(self.hook))

    def hook(self, m, inp, out):
        x = inp[0]
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1]
            self.total += out.numel() * (m.in_channels // m.groups) * k
        elif isinstance(m, nn.ConvTranspose2d):
            k = m.kernel_size[0] * m.kernel_size[1]
            self.total += x.numel() * (m.out_channels // m.groups) * k
        elif isinstance(m, nn.Linear):
            self.total += (x.numel() // m.in_features) * m.in_features * m.out_features
        elif isinstance(m, nn.GRUCell):
            self.total += x.shape[0] * 3 * (m.input_size + m.hidden_size) * m.hidden_size

    def remove(self):
        for h in self.handles:
            h.remove()


def count(model, *inputs):
    model.eval()
    c = MacCounter(model)
    model(*inputs)
    c.remove()
    return c.total


def conv(pos, cout, cin_per_group, kh, kw=None):
    kw = kh if kw is None else kw
    return pos * cout * cin_per_group * kh * kw


# ---------------------------------------------------------------- 1989-2005
def alvinn_1989():
    # Pomerleau (1989): 1,217 inputs (30x32 video, 8x32 range, 1 feedback) -> 29 hidden -> 46 outputs
    return 1217 * 29 + 29 * 46


def alvinn_1990():
    # Pomerleau (1990): 30x32 = 960 inputs -> 5 hidden -> 30 outputs
    return 960 * 5 + 5 * 30


def dave_2005():
    # LeCun et al. (2005): 6 planes 149x58 (YUV left + YUV right).
    # L1: 6 maps 147x56, 3x3 kernels; 2 maps see 3 planes, 4 maps see 6 planes = 30 kernels
    # L3: 24 maps 45x12, 96 kernels of 5x3 (partial connection)
    # L5: 100 units, 2400 kernels of 9x4 (full connection from 24 maps of 9x4)
    # Output: 2 units from 100
    l1 = 147 * 56 * 30 * 9
    l3 = 45 * 12 * 96 * 15
    l5 = 2400 * 36
    out = 100 * 2
    return l1 + l3 + l5 + out


# ---------------------------------------------------------------- PilotNet
class PilotNet2016(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 24, 5, 2), nn.ReLU(), nn.Conv2d(24, 36, 5, 2), nn.ReLU(),
            nn.Conv2d(36, 48, 5, 2), nn.ReLU(), nn.Conv2d(48, 64, 3), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(1152, 1164), nn.ReLU(), nn.Linear(1164, 100), nn.ReLU(),
            nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10), nn.ReLU(), nn.Linear(10, 1))

    def forward(self, x):
        return self.f(x)


def pilotnet_2020():
    # Bojarski et al. (2020) Table 1 output sizes. Residual block per Fig. 15:
    # 3x3 stride 2, 3x3 stride 1, plus 1x1 stride 2 shortcut (one of each per block assumed).
    sizes = [(3, 113, 209), (48, 57, 105), (72, 30, 53), (96, 15, 27), (128, 8, 14)]
    m = 0
    for (ci, _, _), (co, h, w) in zip(sizes[:-1], sizes[1:]):
        m += conv(h * w, co, ci, 3) + conv(h * w, co, co, 3) + conv(h * w, co, ci, 1)
    m += conv(6 * 12, 192, 128, 3) + conv(4 * 10, 256, 192, 3)
    m += 10240 * 256 + 256 * 256 + 256 * 128 + 128 * 96 + 96 * 10   # Linear 5 output taken as 10
    return m


# ---------------------------------------------------------------- CARLA agents
class CIL2018(nn.Module):
    """carla-simulator/imitation-learning, imitation_learning_network.py (VALID padding)."""
    def __init__(self):
        super().__init__()
        spec = [(3, 32, 5, 2), (32, 32, 3, 1), (32, 64, 3, 2), (64, 64, 3, 1),
                (64, 128, 3, 2), (128, 128, 3, 1), (128, 256, 3, 1), (256, 256, 3, 1)]
        self.convs = nn.Sequential(*[nn.Conv2d(a, b, k, s) for a, b, k, s in spec])
        self.fc = nn.Sequential(nn.Linear(256 * 2 * 16, 512), nn.Linear(512, 512))  # flatten size checked in forward
        self.speed = nn.Sequential(nn.Linear(1, 128), nn.Linear(128, 128))
        self.join = nn.Linear(512 + 128, 512)
        self.branches = nn.ModuleList([nn.Sequential(nn.Linear(512, 256), nn.Linear(256, 256), nn.Linear(256, 3)) for _ in range(4)])
        self.speed_branch = nn.Sequential(nn.Linear(512, 256), nn.Linear(256, 256), nn.Linear(256, 1))

    def forward(self, x, v):
        h = self.convs(x)
        assert h.shape[1:] == (256, 2, 16), h.shape
        f = self.fc(h.flatten(1))
        j = self.join(torch.cat([f, self.speed(v)], 1))
        return [b(j) for b in self.branches] + [self.speed_branch(f)]


class CILRS2019(nn.Module):
    """coiltraine configs/baselines/resnet34imnet.yaml: ResNet34 (512 outputs), speed MLP 128-128,
    join 512, 4 command branches 256-256-3, speed branch 256-256-1. Input 3x88x200."""
    def __init__(self):
        super().__init__()
        self.perception = torchvision.models.resnet34(num_classes=512)
        self.speed = nn.Sequential(nn.Linear(1, 128), nn.Linear(128, 128))
        self.join = nn.Linear(512 + 128, 512)
        self.branches = nn.ModuleList([nn.Sequential(nn.Linear(512, 256), nn.Linear(256, 256), nn.Linear(256, 3)) for _ in range(4)])
        self.speed_branch = nn.Sequential(nn.Linear(512, 256), nn.Linear(256, 256), nn.Linear(256, 1))

    def forward(self, x, v):
        f = self.perception(x)
        j = self.join(torch.cat([f, self.speed(v)], 1))
        return [b(j) for b in self.branches] + [self.speed_branch(f)]


class LBC2019(nn.Module):
    """LearningByCheating bird_view/models/image.py: ResNet34 trunk (no fc) on 3x160x384,
    velocity tiled to 128 channels, three 3x3 stride-2 transposed convs (640->256->128->64),
    four 1x1 heads of 5 waypoints each."""
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet34()
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(512 + 128, 256, 3, 2, 1, 1), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 3, 2, 1, 1), nn.ReLU())
        self.heads = nn.ModuleList([nn.Conv2d(64, 5, 1) for _ in range(4)])

    def forward(self, x, v):
        h = self.trunk(x)
        b, c, kh, kw = h.shape
        h = torch.cat([h, v[:, None, None, None].repeat(1, 128, kh, kw)], 1)
        h = self.deconv(h)
        assert h.shape[-2:] == (40, 96), h.shape
        return [hd(h) for hd in self.heads]


class TCP2022(nn.Module):
    """OpenDriveLab/TCP TCP/model.py, re-declared with the same layer sizes. Input 3x256x900."""
    def __init__(self):
        super().__init__()
        L = nn.Linear
        self.perception = torchvision.models.resnet34()  # fc 512 -> 1000 kept, as in TCP
        r = self.perception
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.measurements = nn.Sequential(L(9, 128), L(128, 128))
        self.join_traj = nn.Sequential(L(128 + 1000, 512), L(512, 512), L(512, 256))
        self.join_ctrl = nn.Sequential(L(128 + 512, 512), L(512, 512), L(512, 256))
        self.speed_branch = nn.Sequential(L(1000, 256), L(256, 256), L(256, 1))
        self.value_branch_traj = nn.Sequential(L(256, 256), L(256, 256), L(256, 1))
        self.value_branch_ctrl = nn.Sequential(L(256, 256), L(256, 256), L(256, 1))
        self.policy_head = nn.Sequential(L(256, 256), L(256, 256))
        self.decoder_ctrl = nn.GRUCell(256 + 4, 256)
        self.output_ctrl = nn.Sequential(L(256, 256), L(256, 256))
        self.dist_mu = L(256, 2)
        self.dist_sigma = L(256, 2)
        self.decoder_traj = nn.GRUCell(4, 256)
        self.output_traj = L(256, 2)
        self.init_att = nn.Sequential(L(128, 256), L(256, 29 * 8))
        self.wp_att = nn.Sequential(L(512, 256), L(256, 29 * 8))
        self.merge = nn.Sequential(L(512 + 256, 512), L(512, 256))

    def forward(self, img, state, tp):
        cnn = self.trunk(img)
        assert cnn.shape[-2:] == (8, 29), cnn.shape
        emb = self.perception.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(cnn, 1), 1))
        self.speed_branch(emb)
        m = self.measurements(state)
        z = self.join_traj(torch.cat([emb, m], 1))
        self.value_branch_traj(z)
        x = torch.zeros(1, 2)
        hs = []
        for _ in range(4):
            z = self.decoder_traj(torch.cat([x, tp], 1), z)
            hs.append(z)
            x = self.output_traj(z) + x
        att = self.init_att(m).view(-1, 1, 8, 29)
        f = (cnn * att).sum((2, 3))
        x = self.join_ctrl(torch.cat([f, m], 1))
        self.value_branch_ctrl(x)
        p = self.policy_head(x)
        mu, sg = self.dist_mu(p), self.dist_sigma(p)
        h = torch.zeros(1, 256)
        for i in range(4):
            h = self.decoder_ctrl(torch.cat([x, mu, sg], 1), h)
            a = self.wp_att(torch.cat([h, hs[i]], 1)).view(-1, 1, 8, 29)
            nf = (cnn * a).sum((2, 3))
            x = self.output_ctrl(self.merge(torch.cat([h, nf], 1))) + x
            p = self.policy_head(x)
            mu, sg = self.dist_mu(p), self.dist_sigma(p)
        return mu


# ---------------------------------------------------------------- AutoRally (Pan et al. 2018)
class AutoRally2018(nn.Module):
    """Fig. 3: conv 32,32 / pool / 64,64 / pool / 128,128 / pool, 3x3 kernels, on 3x80x160.
    'Same' padding assumed. FC widths are not given; the whole DNN has ~10 million parameters,
    so the first FC (25,600 inputs) is taken as 25,600 x 384 (9.8 M weights) and the rest small."""
    def __init__(self):
        super().__init__()
        c = lambda a, b: nn.Conv2d(a, b, 3, padding=1)
        self.f = nn.Sequential(c(3, 32), c(32, 32), nn.MaxPool2d(2), c(32, 64), c(64, 64), nn.MaxPool2d(2),
                               c(64, 128), c(128, 128), nn.MaxPool2d(2), nn.Flatten(),
                               nn.Linear(128 * 10 * 20, 384), nn.Linear(384, 64))
        self.wheel = nn.Linear(4, 64)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.Linear(64, 2))

    def forward(self, x, w):
        return self.head(torch.cat([self.f(x), self.wheel(w)], 1))


# ---------------------------------------------------------------- NAVSIM Latent TransFuser
def gpt_macs(tokens, C, n_layer, block_exp=4):
    # per layer: qkv (3C^2) + proj (C^2) + MLP (2 * block_exp * C^2) per token, plus QK^T and AV
    per_tok = 3 * C * C + C * C + 2 * block_exp * C * C
    return n_layer * (tokens * per_tok + 2 * tokens * tokens * C)


def ltf_2024():
    """autonomousvision/navsim agents/transfuser (latent=True): two timm ResNet34 encoders,
    image 3x256x1024 and a learned 1x256x256 'latent' in place of LiDAR; GPT fusion after
    each of the 4 stages over 8x32 image + 8x8 BEV tokens (n_layer 2, block_exp 4);
    FPN top-down (64 channels); transformer decoder (3 layers, d=256, ffn 1024) with
    31 queries over 65 key/value tokens; small heads."""
    img = timm.create_model("resnet34", pretrained=False, features_only=True)
    lid = timm.create_model("resnet34", pretrained=False, features_only=True, in_chans=1)
    m = count(img, torch.zeros(1, 3, 256, 1024)) + count(lid, torch.zeros(1, 1, 256, 256))
    tokens = 8 * 32 + 8 * 8
    for C in (64, 128, 256, 512):
        m += gpt_macs(tokens, C, 2)
    # c5_conv 512->64 at 8x8; up_conv5 3x3 64->64 at 16x16; up_conv4 3x3 at 64x64 (256/4)
    m += conv(8 * 8, 64, 512, 1) + conv(16 * 16, 64, 64, 3) + conv(64 * 64, 64, 64, 3)
    # bev_downscale 512->256 at 8x8, status encoding
    m += conv(8 * 8, 256, 512, 1) + 8 * 256
    # BEV semantic head: 3x3 64->64 then 1x1 64->7 at 64x64
    m += conv(64 * 64, 64, 64, 3) + conv(64 * 64, 7, 64, 1)
    # transformer decoder: 3 layers; self-attn over 31 queries, cross-attn to 65 tokens, FFN 256-1024
    d, q, kv = 256, 31, 65
    per_layer = (4 * d * d * q + 2 * q * q * d) + (2 * d * d * q + 2 * d * d * kv + 2 * q * kv * d) + 2 * q * d * 1024
    m += 3 * per_layer
    m += 2 * (d * 1024) + 30 * (d * 1024 + 1024 * 5 + d)  # trajectory and agent heads (approx.)
    return m


# ---------------------------------------------------------------- openpilot Supercombo 2021 (Chen et al. 2022)
def supercombo_2021():
    """Chen et al. (2022): EfficientNet-B2 on 12x128x256 (two YUV frames), 1408x4x8 output,
    3x3 conv to 32 channels, flatten 1024, GRU width 512, then fully connected heads
    (head sizes not given; not counted)."""
    eff = timm.create_model("efficientnet_b2", pretrained=False, in_chans=12, num_classes=0, global_pool="")
    m = count(eff, torch.zeros(1, 12, 128, 256))
    m += conv(4 * 8, 32, 1408, 3)
    m += 3 * (1024 + 8 + 2 + 512) * 512   # GRU over feature + desire (8) + traffic convention (2)
    return m


# ---------------------------------------------------------------- Bench2Drive VAD-Base and UniAD-Base
def fpn_macs(chs, sizes, out=256, extra_levels=1):
    m = 0
    for c, (h, w) in zip(chs, sizes):
        m += conv(h * w, out, c, 1) + conv(h * w, out, out, 3)
    h, w = sizes[-1]
    for _ in range(extra_levels):
        h, w = math.ceil(h / 2), math.ceil(w / 2)
        m += conv(h * w, out, out, 3)
    return m


def bevformer_encoder_macs(n_layers, nq, img_tokens, cams_hit=2, d=256, ffn=512,
                           tsa_points=4, sca_points=8, sca_levels=4, heads=8):
    """BEVFormer encoder layer (TemporalSelfAttention + SpatialCrossAttention + FFN), linear
    projections only; deformable sampling itself is bilinear interpolation (not counted).
    cams_hit: cameras each BEV query is projected into (estimate)."""
    tsa = 2 * nq * d * d                       # value_proj on current and previous BEV
    tsa += nq * (2 * d) * (2 * heads * 1 * tsa_points * 2)   # sampling offsets
    tsa += nq * (2 * d) * (2 * heads * 1 * tsa_points)       # attention weights
    tsa += nq * d * d                          # output proj
    sca = img_tokens * d * d                   # value_proj on all camera feature tokens
    sca += cams_hit * nq * d * (heads * sca_levels * sca_points * 2 + heads * sca_levels * sca_points)
    sca += nq * d * d                          # output proj
    f = nq * 2 * d * ffn
    return n_layers * (tsa + sca + f)


def vad_base_b2d():
    """Bench2DriveZoo VAD_base_e2e_b2d.py: 6 cameras 1600x900 scaled 0.8 -> 1280x720, padded to 1280x736.
    ResNet50 stages 2-4 + FPN (4 levels, 256 ch). BEVFormer encoder 6 layers, 200x200 BEV."""
    r = torchvision.models.resnet50()
    trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
    bb = count(trunk, torch.zeros(1, 3, 736, 1280))
    sizes = [(92, 160), (46, 80), (23, 40)]
    fpn = fpn_macs([512, 1024, 2048], sizes, extra_levels=1)
    img_tokens = 6 * (92 * 160 + 46 * 80 + 23 * 40 + 12 * 20)
    enc = bevformer_encoder_macs(6, 200 * 200, img_tokens)
    return 6 * bb, 6 * fpn, enc


def uniad_base_b2d():
    """Bench2DriveZoo uniad base_e2e_b2d.py: 6 cameras 1600x900 padded to 1600x928, ResNet101
    (DCNv2 in stages 3-4, counted as ordinary 3x3 conv plus its offset/mask conv) + FPN 4 levels.
    BEVFormer encoder 6 layers, 200x200 BEV."""
    r = torchvision.models.resnet101()
    trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
    bb = count(trunk, torch.zeros(1, 3, 928, 1600))
    # DCNv2 offset+mask conv: 3x3, 27 output channels, on every 3x3 conv of layer3 (23 blocks) and layer4 (3 blocks)
    dcn = 23 * conv(58 * 100, 27, 256, 3) + 3 * conv(29 * 50, 27, 512, 3)
    sizes = [(116, 200), (58, 100), (29, 50)]
    fpn = fpn_macs([512, 1024, 2048], sizes, extra_levels=1)
    img_tokens = 6 * (116 * 200 + 58 * 100 + 29 * 50 + 15 * 25)
    enc = bevformer_encoder_macs(6, 200 * 200, img_tokens)
    return 6 * (bb + dcn), 6 * fpn, enc


if __name__ == "__main__":
    rows = {}
    rows["ALVINN 1989"] = alvinn_1989()
    rows["ALVINN 1990"] = alvinn_1990()
    rows["DAVE 2005"] = dave_2005()
    rows["PilotNet 2016"] = count(PilotNet2016(), torch.zeros(1, 3, 66, 200))
    rows["PilotNet 2020"] = pilotnet_2020()
    rows["CIL 2018"] = count(CIL2018(), torch.zeros(1, 3, 88, 200), torch.zeros(1, 1))
    rows["CILRS 2019"] = count(CILRS2019(), torch.zeros(1, 3, 88, 200), torch.zeros(1, 1))
    rows["LBC 2019"] = count(LBC2019(), torch.zeros(1, 3, 160, 384), torch.zeros(1))
    rows["TCP 2022"] = count(TCP2022(), torch.zeros(1, 3, 256, 900), torch.zeros(1, 9), torch.zeros(1, 2))
    rows["AutoRally 2018"] = count(AutoRally2018(), torch.zeros(1, 3, 80, 160), torch.zeros(1, 4))
    rows["Supercombo 2021 (Chen)"] = supercombo_2021()
    rows["NAVSIM LTF 2024"] = ltf_2024()
    for name, fn in [("VAD-Base B2D", vad_base_b2d), ("UniAD-Base B2D", uniad_base_b2d)]:
        bb, fpn, enc = fn()
        print(f"{name}: backbone {bb:.4g}  FPN {fpn:.4g}  BEV encoder {enc:.4g} MAC")
        rows[name + " (backbone+FPN+encoder)"] = bb + fpn + enc
    for k, v in rows.items():
        print(f"{k:42s} {v:12.4g} MAC  {2 * v:12.4g} FLOP per pass")
