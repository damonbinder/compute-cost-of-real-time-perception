"""Count multiply-accumulates (MACs) for the other-sounds rows.

Networks are built without weights and counted with fvcore (one unit per MAC
for conv, linear and matmul). FLOP = 2 x MAC is applied when the rows are written.
Mechanical front ends (STFT, mel filterbank, MFCC, wavelet transform) are not
counted here. Recurrent layers and transformer blocks are counted with explicit
formulas, because fvcore skips LSTM/GRU and timm's fused attention; the
transformer formula is checked against fvcore on timm's ViT-B/16 first.

Run with the still-image-networks venv:
    python count_sounds.py > count_output.txt
Prints one line per network: name, MACs per pass, params.
"""
import os
import sys
import types
import json
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from fvcore.nn import FlopCountAnalysis

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "sources")
RESULTS = {}


def macs(model, *inputs):
    model.eval()
    fca = FlopCountAnalysis(model, inputs)
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return fca.total()


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def report(name, m, p=None, note=""):
    RESULTS[name] = {"macs": float(m), "params": None if p is None else int(p), "note": note}
    ps = f"{p/1e6:.3f}M" if p is not None else "-"
    print(f"{name:55s} MACs/pass {m:.4e}  params {ps}  {note}", flush=True)


# ------------------------------------------------------------------ transformer formula
def vit_macs(tokens, width, depth, mlp):
    """Pre-norm transformer blocks: qkv 3ND^2, proj ND^2, MLP 2*N*D*mlp,
    attention scores and weighted sum 2*N^2*D."""
    N, D = tokens, width
    return depth * (4 * N * D * D + 2 * N * D * mlp + 2 * N * N * D)


def check_vit_formula():
    import timm
    m = timm.create_model("vit_base_patch16_224", pretrained=False)
    fv = macs(m, torch.zeros(1, 3, 224, 224))
    form = vit_macs(197, 768, 12, 3072) + 196 * 768 * 768 + 768 * 1000
    print(f"ViT-B/16 check: fvcore {fv:.4e}  formula {form:.4e}  ratio {form/fv:.4f} "
          f"(fvcore omits the attention products, 12*2*197^2*768 = {12*2*197**2*768:.3e})")


def gru_macs(n_in, hidden, bidirectional):
    return 3 * hidden * (n_in + hidden) * (2 if bidirectional else 1)


def lstm_macs(n_in, hidden, bidirectional):
    return 4 * hidden * (n_in + hidden) * (2 if bidirectional else 1)


# ------------------------------------------------------------------ Piczak 2015 ConvNet (long segments)
class PiczakCNN(nn.Module):
    """Piczak (2015) Fig. 2 / Sec. 3.2: input 2 x 60 bands x T frames (log-mel + delta);
    conv 80 filters 57x6 stride 1; maxpool 4x3 stride 1x3; conv 80 filters 1x3;
    maxpool 1x3 stride 1x3; FC 5000; FC 5000; softmax over classes. No padding stated."""
    def __init__(self, frames, n_cls):
        super().__init__()
        self.c1 = nn.Conv2d(2, 80, (57, 6))
        self.p1 = nn.MaxPool2d((4, 3), (1, 3))
        self.c2 = nn.Conv2d(80, 80, (1, 3))
        self.p2 = nn.MaxPool2d((1, 3), (1, 3))
        with torch.no_grad():
            n = self.p2(self.c2(self.p1(self.c1(torch.zeros(1, 2, 60, frames))))).numel()
        self.f1 = nn.Linear(n, 5000)
        self.f2 = nn.Linear(5000, 5000)
        self.f3 = nn.Linear(5000, n_cls)

    def forward(self, x):
        x = self.p2(F.relu(self.c2(self.p1(F.relu(self.c1(x))))))
        x = x.flatten(1)
        return self.f3(F.relu(self.f2(F.relu(self.f1(x)))))


# ------------------------------------------------------------------ EnvNet-v2 (Tokozume et al. 2018, Table 4)
class EnvNetV2(nn.Module):
    def __init__(self, n_cls=50):
        super().__init__()
        c = lambda i, o, k, s=(1, 1): nn.Conv2d(i, o, k, s)
        self.conv1 = c(1, 32, (1, 64), (1, 2))
        self.conv2 = c(32, 64, (1, 16), (1, 2))
        self.pool2 = nn.MaxPool2d((1, 64), (1, 64))
        self.conv3 = c(1, 32, (8, 8)); self.conv4 = c(32, 32, (8, 8))
        self.pool4 = nn.MaxPool2d((5, 3), (5, 3))
        self.conv5 = c(32, 64, (1, 4)); self.conv6 = c(64, 64, (1, 4))
        self.pool6 = nn.MaxPool2d((1, 2), (1, 2))
        self.conv7 = c(64, 128, (1, 2)); self.conv8 = c(128, 128, (1, 2))
        self.pool8 = nn.MaxPool2d((1, 2), (1, 2))
        self.conv9 = c(128, 256, (1, 2)); self.conv10 = c(256, 256, (1, 2))
        self.pool10 = nn.MaxPool2d((1, 2), (1, 2))
        self.fc11 = nn.Linear(256 * 10 * 8, 4096)
        self.fc12 = nn.Linear(4096, 4096)
        self.fc13 = nn.Linear(4096, n_cls)

    def forward(self, x):
        x = self.pool2(F.relu(self.conv2(F.relu(self.conv1(x)))))
        x = x.permute(0, 2, 1, 3)
        x = self.pool4(F.relu(self.conv4(F.relu(self.conv3(x)))))
        x = self.pool6(F.relu(self.conv6(F.relu(self.conv5(x)))))
        x = self.pool8(F.relu(self.conv8(F.relu(self.conv7(x)))))
        x = self.pool10(F.relu(self.conv10(F.relu(self.conv9(x)))))
        assert tuple(x.shape[1:]) == (256, 10, 8), x.shape
        x = x.flatten(1)
        return self.fc13(F.relu(self.fc12(F.relu(self.fc11(x)))))


# ------------------------------------------------------------------ Valenti et al. 2016 (DCASE 2016 ASC)
class ValentiCNN(nn.Module):
    """60 log-mel bands x 150 frames (3 s at 20 ms hop); conv 128 5x5; maxpool 5x5;
    conv 256 5x5; max over the whole sequence and 4 frequency bands; FC 15.
    'same' padding assumed (it makes the 4-band final pooling come out evenly)."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 128, 5, padding=2)
        self.c2 = nn.Conv2d(128, 256, 5, padding=2)
        self.fc = nn.Linear(256 * 4, 15)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 5)          # 60x150 -> 12x30
        x = F.relu(self.c2(x))                            # 12x30
        x = F.max_pool2d(x, (3, x.shape[-1]))             # 4x1
        return self.fc(x.flatten(1))


# ------------------------------------------------------------------ Kiskin et al. 2017 mosquito CNN
class KiskinCNN(nn.Module):
    """Wavelet input 256 scales x 10 frames; one conv layer Nk=32, k=5; dense Nd=128; 2 outputs
    (Table 1 bold). No padding or pooling described."""
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(1, 32, 5)
        self.d = nn.Linear(32 * 252 * 6, 128)
        self.o = nn.Linear(128, 2)

    def forward(self, x):
        return self.o(F.relu(self.d(F.relu(self.c(x)).flatten(1))))


# ------------------------------------------------------------------ Dong 2018 GTZAN CNN
class DongCNN(nn.Module):
    """64 mel x 256 frames; conv 64 3x3; maxpool 2x4; conv 64 3x5; maxpool 2x4; FC 32; FC 10.
    Valid padding assumed (not stated)."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 64, 3)
        self.c2 = nn.Conv2d(64, 64, (3, 5))
        with torch.no_grad():
            n = self._f(torch.zeros(1, 1, 64, 256)).numel()
        self.f1 = nn.Linear(n, 32)
        self.f2 = nn.Linear(32, 10)

    def _f(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), (2, 4))
        return F.max_pool2d(F.relu(self.c2(x)), (2, 4))

    def forward(self, x):
        return self.f2(F.relu(self.f1(self._f(x).flatten(1))))


# ------------------------------------------------------------------ Zielinski et al. 2020 spatial-scene CNN
class ZielinskiCNN(nn.Module):
    """4 spectrograms x 150 bands x 349 frames; five 3x3 convs with 32/64/128/256/512 filters,
    four max-pool layers, 512x5x5 at the last conv; FC 512, 128, 16, softmax 3.
    The pooling sizes are not given in the text; frequency 150->5 is consistent with valid
    3x3 convs and 2x2 pools, and time 349->5 needs larger time pooling. Assumed: valid
    convs; pools (2,3),(2,3),(2,2),(2,2) in (freq,time), which gives 5x5."""
    def __init__(self):
        super().__init__()
        ch = [4, 32, 64, 128, 256, 512]
        self.convs = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3) for i in range(5)])
        self.pools = [(2, 3), (2, 3), (2, 2), (2, 2)]
        with torch.no_grad():
            n = self._f(torch.zeros(1, 4, 150, 349)).shape
        self.shape = tuple(n)
        self.f1 = nn.Linear(int(torch.tensor(n[1:]).prod()), 512)
        self.f2 = nn.Linear(512, 128)
        self.f3 = nn.Linear(128, 16)
        self.f4 = nn.Linear(16, 3)

    def _f(self, x):
        for i, c in enumerate(self.convs):
            x = F.relu(c(x))
            if i < 4:
                x = F.max_pool2d(x, self.pools[i])
        return x

    def forward(self, x):
        x = self._f(x).flatten(1)
        return self.f4(F.relu(self.f3(F.relu(self.f2(F.relu(self.f1(x)))))))


# ------------------------------------------------------------------ YAMNet / VGGish (tensorflow/models)
class YAMNet(nn.Module):
    defs = [("conv", 2, 32), ("sep", 1, 64), ("sep", 2, 128), ("sep", 1, 128), ("sep", 2, 256),
            ("sep", 1, 256), ("sep", 2, 512)] + [("sep", 1, 512)] * 5 + [("sep", 2, 1024), ("sep", 1, 1024)]

    def __init__(self):
        super().__init__()
        layers, cin = [], 1
        for kind, s, cout in self.defs:
            if kind == "conv":
                layers += [nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.ReLU()]
            else:
                layers += [nn.Conv2d(cin, cin, 3, s, 1, groups=cin, bias=False), nn.ReLU(),
                           nn.Conv2d(cin, cout, 1, bias=False), nn.ReLU()]
            cin = cout
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(1024, 521)

    def forward(self, x):
        return self.fc(self.body(x).mean((2, 3)))


class VGGish(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Conv2d(i, o, 3, 1, 1)
        self.f = nn.Sequential(c(1, 64), nn.ReLU(), nn.MaxPool2d(2), c(64, 128), nn.ReLU(), nn.MaxPool2d(2),
                               c(128, 256), nn.ReLU(), c(256, 256), nn.ReLU(), nn.MaxPool2d(2),
                               c(256, 512), nn.ReLU(), c(512, 512), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Sequential(nn.Linear(512 * 6 * 4, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(),
                                nn.Linear(4096, 128))

    def forward(self, x):
        return self.fc(self.f(x).flatten(1))


# ------------------------------------------------------------------ Onsets and Frames conv stack (Magenta defaults)
class OFConvStack(nn.Module):
    """temporal/freq sizes 3x3, filters 48/48/96, freq pools 1/2/2, 'SAME' padding, FC 768."""
    def __init__(self, bins=229):
        super().__init__()
        self.c1 = nn.Conv2d(1, 48, 3, padding=1)
        self.c2 = nn.Conv2d(48, 48, 3, padding=1)
        self.c3 = nn.Conv2d(48, 96, 3, padding=1)
        f = ((bins // 2) // 2)
        self.fc = nn.Linear(96 * f, 768)

    def forward(self, x):  # x: (B,1,T,F)
        x = F.relu(self.c1(x))
        x = F.max_pool2d(F.relu(self.c2(x)), (1, 2))
        x = F.max_pool2d(F.relu(self.c3(x)), (1, 2))
        x = x.permute(0, 2, 1, 3).flatten(2)
        return self.fc(x)


def stub_torchlibrosa():
    """PANNs imports torchlibrosa for its STFT/mel layers. Those are the mechanical front end,
    not counted, so they are replaced by stubs that return a zero log-mel of the right shape."""
    tl = types.ModuleType("torchlibrosa"); stft = types.ModuleType("torchlibrosa.stft")
    aug = types.ModuleType("torchlibrosa.augmentation")

    class Spectrogram(nn.Module):
        def __init__(self, n_fft, hop_length, **kw):
            super().__init__(); self.hop = hop_length; self.nf = n_fft // 2 + 1

        def forward(self, x):
            return torch.zeros(x.shape[0], 1, x.shape[-1] // self.hop + 1, self.nf)

    class LogmelFilterBank(nn.Module):
        def __init__(self, n_mels, **kw):
            super().__init__(); self.n = n_mels

        def forward(self, x):
            return torch.zeros(x.shape[0], 1, x.shape[2], self.n)

    class SpecAugmentation(nn.Module):
        def __init__(self, **kw):
            super().__init__()

        def forward(self, x):
            return x

    stft.Spectrogram = Spectrogram; stft.LogmelFilterBank = LogmelFilterBank
    aug.SpecAugmentation = SpecAugmentation
    sys.modules["torchlibrosa"] = tl; sys.modules["torchlibrosa.stft"] = stft
    sys.modules["torchlibrosa.augmentation"] = aug
    pu = types.ModuleType("pytorch_utils")
    pu.do_mixup = lambda x, l: x; pu.interpolate = lambda x, r: x
    pu.pad_framewise_output = lambda x, n: x
    sys.modules["pytorch_utils"] = pu


def main():
    check_vit_formula()

    # ---- ESC-50 / ESC-10 small CNNs
    m = PiczakCNN(101, 50)
    report("Piczak2015 LP segment (2x60x101), 50 classes", macs(m, torch.zeros(1, 2, 60, 101)), nparams(m))
    m = PiczakCNN(101, 10)
    report("Piczak2015 LP segment (2x60x101), 10 classes", macs(m, torch.zeros(1, 2, 60, 101)), nparams(m))
    m = EnvNetV2(50)
    report("EnvNet-v2 one 66,650-sample crop, 50 classes", macs(m, torch.zeros(1, 1, 1, 66650)), nparams(m))
    m = EnvNetV2(10)
    report("EnvNet-v2 one 66,650-sample crop, 10 classes", macs(m, torch.zeros(1, 1, 1, 66650)), nparams(m))

    sys.path.insert(0, os.path.join(SRC, "acdnet_code"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("acd_models", os.path.join(SRC, "acdnet_code", "torch_resources_models.py"))
    acd = importlib.util.module_from_spec(spec); spec.loader.exec_module(acd)
    for ncls in (50, 10):
        m = acd.GetACDNetModel(30225, ncls, 20000)
        report(f"ACDNet one 30,225-sample crop, {ncls} classes", macs(m, torch.zeros(1, 1, 1, 30225)), nparams(m))
        m = acd.GetACDNetModel(30225, ncls, 20000, channel_config=[7, 20, 10, 14, 22, 31, 35, 41, 51, 67, 69, 48])
        report(f"Micro-ACDNet one 30,225-sample crop, {ncls} classes", macs(m, torch.zeros(1, 1, 1, 30225)), nparams(m))

    # ---- PANNs (front end stubbed)
    stub_torchlibrosa()
    sys.path.insert(0, os.path.join(SRC, "panns_code"))
    import models as panns
    for cls, name in ((panns.Cnn14, "PANNs CNN14"), (panns.MobileNetV1, "PANNs MobileNetV1")):
        for secs, ncls in ((10, 527), (5, 50)):
            m = cls(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                    classes_num=ncls)
            report(f"{name} {secs} s at 32 kHz, {ncls} classes", macs(m, torch.zeros(1, 32000 * secs)), nparams(m))
    sys.path.remove(os.path.join(SRC, "panns_code")); del sys.modules["models"]

    # ---- EfficientAT MobileNetV3 (mn04, mn10)
    sys.path.insert(0, os.path.join(SRC, "efficientat_code"))
    hu = types.ModuleType("helpers.utils"); hu.NAME_TO_WIDTH = lambda n: None  # utils.py reads a csv at import
    sys.modules["helpers.utils"] = hu
    from models.mn.model import get_model as get_mn
    for w, tag in ((0.4, "mn04"), (1.0, "mn10")):
        for frames, secs, ncls in ((1000, 10, 527), (500, 5, 50), (1000, 10, 20)):
            m = get_mn(num_classes=ncls, width_mult=w, input_dim_t=frames)
            report(f"EfficientAT {tag} {secs} s (128x{frames} mel), {ncls} classes",
                   macs(m, torch.zeros(1, 1, 128, frames)), nparams(m))

    # ---- AST (DeiT-B, 16x16 patches, stride 10 in both axes, 2 class tokens)
    def ast(frames):
        nf = (128 - 16) // 10 + 1
        nt = (frames - 16) // 10 + 1
        npatch = nf * nt
        return vit_macs(npatch + 2, 768, 12, 3072) + npatch * 768 * 256, npatch
    for frames, label in ((1024, "AudioSet 10.24 s"), (512, "ESC-50 5 s")):
        mm, n = ast(frames)
        report(f"AST {label} ({frames} frames, {n} patches)", mm, None, "formula")

    # ---- BEATs (ViT-B, 16x16 non-overlapping patches, 128 mel, 10 ms)
    for frames, label in ((998, "AudioSet 10 s"), (498, "ESC-50 5 s")):
        n = (128 // 16) * (frames // 16)
        report(f"BEATs {label} ({n} patches)", vit_macs(n, 768, 12, 3072) + n * 768 * 256, None, "formula")

    # ---- DCASE 2016 ASC
    m = ValentiCNN()
    report("Valenti2016 CNN one 3 s sequence (60x150)", macs(m, torch.zeros(1, 1, 60, 150)), nparams(m))
    gmm = 15 * 2 * 16 * 60  # diagonal GMM log-likelihood: two (60 x 16) matrix products per class per frame
    report("DCASE2016 baseline GMM per frame (15 classes x 16 diag comps x 60 dims)", gmm, None, "formula")

    # ---- Animal sounds
    m = KiskinCNN()
    report("Kiskin2017 mosquito CNN one 320 ms window (256x10)", macs(m, torch.zeros(1, 1, 256, 10)), nparams(m))
    import timm
    m = timm.create_model("efficientnet_b1", pretrained=False, in_chans=1, num_classes=0)
    report("Perch EfficientNet-B1 one 5 s window (1x500x160)", macs(m, torch.zeros(1, 1, 500, 160)), nparams(m))
    m = YAMNet()
    report("YAMNet one 0.96 s patch (96x64)", macs(m, torch.zeros(1, 1, 96, 64)), nparams(m))
    m = VGGish()
    report("VGGish one 0.96 s patch (96x64)", macs(m, torch.zeros(1, 1, 96, 64)), nparams(m))

    # ---- Body sounds: PhysioNet 2022 winner (McDonald et al.) bi-GRU, per 20 ms frame
    nin = 40  # 0-800 Hz at 20 Hz resolution
    g = gru_macs(nin, 60, True) + 2 * gru_macs(120, 60, True) + 120 * 60 + 60 * 40 + 40 * 5
    report("McDonald2022 3-layer biGRU(60) + FC per frame (40 bins)", g, None, "formula")

    # ---- Music
    m = DongCNN()
    report("Dong2018 GTZAN CNN one 3 s segment (64x256)", macs(m, torch.zeros(1, 1, 64, 256)), nparams(m))
    m = ZielinskiCNN()
    report(f"Zielinski2020 CNN one 7 s excerpt (4x150x349), last conv {m.shape}",
           macs(m, torch.zeros(1, 4, 150, 349)), nparams(m), "pooling assumed")
    st = OFConvStack()
    conv_per_frame = macs(st, torch.zeros(1, 1, 100, 229)) / 100
    lstm = lstm_macs(768, 256, True)
    per_frame = (4 * conv_per_frame            # onset, offset, velocity, frame conv stacks
                 + 2 * (lstm + 512 * 88)       # onset and offset biLSTM(256) + FC 88
                 + 768 * 88 + 768 * 88          # velocity FC 88, frame FC 88
                 + lstm_macs(3 * 88, 256, True) + 512 * 88)  # combined biLSTM + FC 88
    report("Onsets&Frames (MAESTRO config) per frame", per_frame, None,
           f"conv stack {conv_per_frame:.4e}/frame, biLSTM(768->256) {lstm:.4e}")
    # Bock & Davies 2020 TCN front convs per frame (Fig. 1 bottom), TCN from parameter count
    front = 79 * 20 * 9 * 1 + 15 * 20 * 20 * 12 + 3 * 20 * 20 * 9
    front_params = (9 * 20 + 20) + (12 * 20 * 20 + 20) + (9 * 20 * 20 + 20)
    report("Bock2020 conv front per frame", front, None, f"front params {front_params}")

    with open(os.path.join(HERE, "count_results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1)


if __name__ == "__main__":
    main()
