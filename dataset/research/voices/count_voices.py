"""Count multiply-accumulates (MACs) for the voices rows.

Networks are built without weights from the public code in sources/code/ (or
rebuilt from the papers) and counted with fvcore, which counts one unit per MAC
for conv, linear, and matmul. FLOP = 2 x MAC. Recurrent layers and Gaussian
mixture scoring are counted with explicit formulas below.

Run with the still-image-networks venv:  python -I count_voices.py [group ...]
Prints one line per network: name, input, MACs per pass, MACs per second of
audio, params. Output is kept in count_output.txt.
"""
import importlib
import math
import os
import sys
import types
import warnings

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "sources", "code")


def macs(model, *inputs):
    model.eval()
    fca = FlopCountAnalysis(model, inputs)
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return fca.total()


def params(model):
    return sum(p.numel() for p in model.parameters())


def report(name, m, secs, p=None, note=""):
    ps = f"{p/1e6:.3f}M" if p is not None else "-"
    print(f"{name:52s} MACs/pass {m:.4e}  audio {secs:5.2f}s  MACs/s {m/secs:.4e}  params {ps}  {note}",
          flush=True)


def pkg(name, path):
    """Register a bare package so submodules import without running __init__."""
    mod = types.ModuleType(name)
    mod.__path__ = [path]
    sys.modules[name] = mod


def gmm_diag_macs(frames, n_gauss, dim):
    """Log-likelihood of one frame under a diagonal GMM, written as a quadratic
    form: sum_d prec_d * x_d^2 - 2 * prec_d * mu_d * x_d (+ constant), i.e. two
    MACs per dimension per Gaussian (x^2 precomputed once per frame)."""
    return frames * n_gauss * 2 * dim


def lstm_macs(T, n_in, hidden, bidirectional=True):
    return T * 4 * hidden * (n_in + hidden) * (2 if bidirectional else 1)


def gru_macs(T, n_in, hidden, bidirectional=False):
    return T * 3 * hidden * (n_in + hidden) * (2 if bidirectional else 1)


# ====================================================================== speaker verification
def speaker():
    pkg("wespeaker", os.path.join(CODE, "wespeaker", "wespeaker"))
    pkg("wespeaker.models", os.path.join(CODE, "wespeaker", "wespeaker", "models"))
    tdnn = importlib.import_module("wespeaker.models.tdnn")
    ecapa = importlib.import_module("wespeaker.models.ecapa_tdnn")
    resnet = importlib.import_module("wespeaker.models.resnet")
    camp = importlib.import_module("wespeaker.models.campplus")
    nets = {
        "WeSpeaker XVEC-TSTP-emb512": lambda: tdnn.XVEC(feat_dim=80, embed_dim=512, pooling_func="TSTP"),
        "WeSpeaker ECAPA_TDNN_GLOB_c512": lambda: ecapa.ECAPA_TDNN_GLOB_c512(feat_dim=80, embed_dim=192, pooling_func="ASTP"),
        "WeSpeaker ECAPA_TDNN_GLOB_c1024": lambda: ecapa.ECAPA_TDNN_GLOB_c1024(feat_dim=80, embed_dim=192, pooling_func="ASTP"),
        "WeSpeaker ResNet34-TSTP-emb256": lambda: resnet.ResNet34(feat_dim=80, embed_dim=256, pooling_func="TSTP"),
        "WeSpeaker ResNet293-TSTP-emb256": lambda: resnet.ResNet293(feat_dim=80, embed_dim=256, pooling_func="TSTP"),
        "WeSpeaker CAM++": lambda: camp.CAMPPlus(feat_dim=80, embed_dim=512, pooling_func="TSTP"),
    }
    for name, f in nets.items():
        m = f()
        # 200 frames (2 s at 10 ms hop): the input of the README's Flops column
        m200 = macs(m, torch.zeros(1, 200, 80))
        report(name + " [200 fr check]", m200, 2.0, params(m))
        # VoxCeleb1-O test utterances: mean 8.2 s (Nagrani et al. 2017, Table 1)
        m820 = macs(m, torch.zeros(1, 820, 80))
        report(name + " [8.2 s]", m820, 8.2, params(m))

    # Kaldi x-vector of Snyder et al. 2018, Table 1: 24-dim filterbanks (SRE16 recipe
    # used by Afshan et al.: 23-dim MFCC), frame layers 512,512,512,512,1500 with
    # contexts 5,3(d2),3(d3),1,1; segment layers 512, 512.
    m = tdnn.XVEC(feat_dim=23, hid_dim=512, stats_dim=1500, embed_dim=512, pooling_func="TSTP")
    for secs in (3.0,):
        T = int(secs * 100)
        report("Kaldi x-vector, 23-dim MFCC (WeSpeaker XVEC layout)", macs(m, torch.zeros(1, T, 23)), secs, params(m))


# ====================================================================== rebuilt CNNs
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.sc = nn.Conv2d(cin, cout, 1, stride, bias=False) if (stride != 1 or cin != cout) else None

    def forward(self, x):
        y = self.c2(torch.relu(self.c1(x)))
        return torch.relu(y + (self.sc(x) if self.sc is not None else x))


class CaiResNet(nn.Module):
    """Cai, Chen and Li (2018) Table 1: Conv1 16 ch; Res1-4 with 16/32/64/128 channels and
    3/4/6/3 basic blocks, downsampling by 2 in Res2-4; average pool over frequency; then SAP
    (one-layer perceptron + context vector) and an FC layer. Input 64-dim Fbank."""

    def __init__(self, n_cls=14, emb=128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1, bias=False)
        layers, cin = [], 16
        for cout, n, s in ((16, 3, 1), (32, 4, 2), (64, 6, 2), (128, 3, 2)):
            for i in range(n):
                layers.append(BasicBlock(cin, cout, s if i == 0 else 1))
                cin = cout
        self.body = nn.Sequential(*layers)
        self.att = nn.Linear(128, 128)
        self.ctx = nn.Linear(128, 1, bias=False)
        self.fc = nn.Linear(128, emb)
        self.out = nn.Linear(emb, n_cls)

    def forward(self, x):  # x: (B, 1, 64, T)
        h = self.body(torch.relu(self.conv1(x))).mean(2).transpose(1, 2)  # (B, T/8, 128)
        w = torch.softmax(self.ctx(torch.tanh(self.att(h))), 1)
        e = (w * h).sum(1)
        return self.out(self.fc(e))


class VoxCelebVGGM(nn.Module):
    """Nagrani, Chung and Zisserman (2017) Table 4, on a 512 x T magnitude spectrogram.
    Padding is not printed; zero padding with the printed output sizes is used (conv1 and
    conv2 unpadded, conv3-5 padded 1). fc7 is the 1024-d embedding layer."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 96, 7, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 256, 5, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(256, 384, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(384, 256, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((5, 3), (3, 2)),
            nn.Conv2d(256, 4096, (9, 1)), nn.ReLU())
        self.fc7 = nn.Linear(4096, 1024)

    def forward(self, x):
        h = self.f(x)
        return self.fc7(h.mean((2, 3)))


class LightSERNet(nn.Module):
    """Light-SERNet V1 (Aftab et al. 2021), models.py of the public code, in PyTorch.
    Input (B, 1, frames, 40 MFCC)."""

    def __init__(self, n_cls=7):
        super().__init__()
        self.p1 = nn.Conv2d(1, 32, (11, 1), padding=(5, 0))
        self.p2 = nn.Conv2d(1, 32, (1, 9), padding=(0, 4))
        self.p3 = nn.Conv2d(1, 32, (3, 3), padding=1)
        self.b = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1, bias=False), nn.ReLU(), nn.AvgPool2d(2, ceil_mode=True),
            nn.Conv2d(64, 96, 3, padding=1, bias=False), nn.ReLU(), nn.AvgPool2d(2, ceil_mode=True),
            nn.Conv2d(96, 128, 3, padding=1, bias=False), nn.ReLU(), nn.AvgPool2d((2, 1), ceil_mode=True),
            nn.Conv2d(128, 160, 3, padding=1, bias=False), nn.ReLU(), nn.AvgPool2d((2, 1), ceil_mode=True),
            nn.Conv2d(160, 320, 1, bias=False), nn.ReLU())
        self.fc = nn.Linear(320, n_cls)

    def forward(self, x):
        pool = lambda t: nn.functional.avg_pool2d(t, 2, ceil_mode=True)
        h = torch.cat([pool(torch.relu(self.p1(x))), pool(torch.relu(self.p2(x))), pool(torch.relu(self.p3(x)))], 1)
        return self.fc(self.b(h).mean((2, 3)))


class LCNN_LSTMsum(nn.Module):
    """LFCC-LCNN-LSTM-sum of Wang and Yamagishi (2021), m_transform and m_before_pooling of
    project/03-asvspoof-mega/lfcc-lcnn-lstmsum-p2s/01/model.py. MaxFeatureMap halves the
    channels. The two BLSTM layers are counted by formula (fvcore skips aten::lstm)."""

    def __init__(self, lfcc_dim=60):
        super().__init__()
        mfm = lambda: MFM()
        self.t = nn.Sequential(
            nn.Conv2d(1, 64, 5, 1, 2), mfm(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 1), mfm(),
            nn.Conv2d(32, 96, 3, 1, 1), mfm(), nn.MaxPool2d(2, 2),
            nn.Conv2d(48, 96, 1), mfm(),
            nn.Conv2d(48, 128, 3, 1, 1), mfm(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 1), mfm(),
            nn.Conv2d(64, 64, 3, 1, 1), mfm(),
            nn.Conv2d(32, 64, 1), mfm(),
            nn.Conv2d(32, 64, 3, 1, 1), mfm(), nn.MaxPool2d(2, 2))
        self.d = (lfcc_dim // 16) * 32
        self.out = nn.Linear(self.d, 64)

    def forward(self, x):  # (B, 1, T, 60)
        h = self.t(x).permute(0, 2, 1, 3).flatten(2)
        return self.out(h.sum(1))


class MFM(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1)
        return torch.max(a, b)


def cnns():
    # Cai et al. 2018 CNN-SAP on LRE07, 10 s test segments, 64-dim Fbank, 10 ms hop assumed
    m = CaiResNet()
    report("Cai 2018 CNN-SAP (ResNet-34 thin, 64 Fbank)", macs(m, torch.zeros(1, 1, 64, 1000)), 10.0, params(m))
    # VoxCeleb1 VGG-M on a 512 x 300 spectrogram (3 s) and on 8.2 s
    m = VoxCelebVGGM()
    report("VoxCeleb1 VGG-M CNN, 3 s", macs(m, torch.zeros(1, 1, 512, 300)), 3.0, params(m))
    report("VoxCeleb1 VGG-M CNN, 8.2 s", macs(m, torch.zeros(1, 1, 512, 820)), 8.2, params(m))
    # Light-SERNet on 3 s: (48000 - 1024 + 256) // 256 = 184 frames of 40 MFCC
    m = LightSERNet()
    report("Light-SERNet V1, 3 s, 40 MFCC", macs(m, torch.zeros(1, 1, 184, 40)), 3.0, params(m))
    # LFCC-LCNN-LSTM-sum: 60-dim LFCC at 100 frames/s; per 4.0 s
    T = 400
    m = LCNN_LSTMsum()
    conv = macs(m, torch.zeros(1, 1, T, 60))
    d = m.d
    lstm = lstm_macs(T // 16, d, d // 2, True) * 2  # two BLSTM layers, input d, d/2 per direction
    report("LFCC-LCNN-LSTM-sum, 4.0 s", conv + lstm, 4.0, params(m) + 2 * 2 * 4 * (d // 2) * (d + d // 2),
           f"conv {conv:.3e} + BLSTM {lstm:.3e}")


# ====================================================================== anti-spoofing (aasist repo)
def spoof():
    import json
    sys.path.insert(0, os.path.join(CODE, "aasist"))
    from models import AASIST as A, RawNet2Spoof as R
    for conf in ("AASIST", "AASIST-L"):
        cfg = json.load(open(os.path.join(CODE, "aasist", "config", conf + ".conf")))["model_config"]
        m = A.Model(cfg)
        x = torch.zeros(1, cfg["nb_samp"])
        total = macs(m, x)
        sinc = (cfg["nb_samp"] - (cfg["first_conv"] + 1) + 1) * 70 * (cfg["first_conv"] + 1)
        report(f"{conf} total incl. fixed sinc", total, cfg["nb_samp"] / 16000, params(m),
               f"sinc {sinc:.4e}; network excl. sinc {total - sinc:.4e}")
    # RawNet2 of Tak et al. (2021) Table 1: fixed sinc 128 filters x 129 taps, maxpool 3,
    # 2 res blocks of 128 then 4 of 512, GRU(1024), FC 1024, output 2; 64000 samples.
    cfg = dict(nb_samp=64000, first_conv=129, in_channels=1, filts=[128, [128, 128], [128, 512], [512, 512]],
               blocks=[2, 4], nb_fc_node=1024, gru_node=1024, nb_gru_layer=1, nb_classes=2)
    m = R.Model(cfg)
    x = torch.zeros(1, 64000)
    conv = macs(m, x)
    # GRU input: (T, 512) after the residual blocks; T read from a forward hook
    T = {}
    h = m.gru.register_forward_hook(lambda mod, i, o: T.update(T=i[0].shape[1]))
    m(x)
    h.remove()
    gru = gru_macs(T["T"], 512, 1024)
    sinc = (64000 - 129 + 1) * 128 * 129
    report("RawNet2 (Tak 2021) total incl. fixed sinc", conv + gru, 4.0, params(m),
           f"conv+fc {conv:.4e}, GRU {gru:.4e} over T={T['T']}, sinc {sinc:.4e}; excl. sinc {conv + gru - sinc:.4e}")


# ====================================================================== self-supervised and Whisper encoders
def hf(name, secs, kind="w2v"):
    import json
    from transformers import (Wav2Vec2Config, Wav2Vec2Model, WavLMConfig, WavLMModel,
                              WhisperConfig)
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    cfg = json.load(open(os.path.join(HERE, "sources", "hf_configs", name + ".json")))
    if cfg["model_type"] == "wav2vec2":
        c = Wav2Vec2Config(**cfg)
        c._attn_implementation = "eager"
        m = Wav2Vec2Model(c)
        x = (torch.zeros(1, int(16000 * secs)),)
    elif cfg["model_type"] == "wavlm":
        c = WavLMConfig(**cfg)
        m = WavLMModel(c)
        x = (torch.zeros(1, int(16000 * secs)),)
    else:
        c = WhisperConfig(**cfg)
        c._attn_implementation = "eager"
        m = WhisperEncoder(c)
        x = (torch.zeros(1, c.num_mel_bins, 3000),)  # Whisper pads every input to 30 s
    return m, x


def ssl():
    for name, secs in (("facebook_wav2vec2-base", 2.56), ("microsoft_wavlm-base", 2.56),
                       ("microsoft_wavlm-large", 2.56), ("facebook_wav2vec2-xls-r-300m", 64600 / 16000)):
        m, x = hf(name, secs)
        tot = macs(m, *x)
        fe = macs(m.feature_extractor, x[0]) if hasattr(m, "feature_extractor") else 0
        # WavLM's attention goes through F.multi_head_attention_forward, whose score and
        # weighted-sum products fvcore does not count; add them by formula (2 x T^2 x D per layer)
        def attn_fix(mm, s_):
            if "wavlm" not in name:
                return 0
            T = int(mm._get_feat_extract_output_lengths(torch.tensor(int(16000 * s_))))
            return mm.config.num_hidden_layers * 2 * T * T * mm.config.hidden_size
        fix = attn_fix(m, secs)
        report(name, tot + fix, secs, params(m), f"conv feature encoder {fe:.4e}; attention added by formula {fix:.3e}")
        # length check: transformer part is quadratic in length
        m2, x2 = hf(name, 3.75)
        report(name + " @3.75 s", macs(m2, *x2) + attn_fix(m2, 3.75), 3.75, None)
    m, x = hf("openai_whisper-large-v3", 30.0)
    report("whisper-large-v3 encoder (one 30 s window)", macs(m, *x), 30.0, params(m))


# ====================================================================== Gaussian-mixture systems (formula)
def gmm():
    # VoxCeleb1 GMM-UBM (Nagrani 2017 Sec 6.2): 13-dim MFCC, 1024 components; test frames
    # scored against the speaker model and the UBM; 100 frames/s assumed.
    report("GMM-UBM 1024 x 13 (VoxCeleb1), 2 GMMs", gmm_diag_macs(100, 1024, 13) * 2, 1.0)
    # ASVspoof 2019 B02 LFCC-GMM: 60-dim LFCC, 20 ms window 10 ms shift, 2 GMMs x 512
    report("ASVspoof2019 B02 LFCC-GMM 2 x 512 x 60", gmm_diag_macs(100, 512, 60) * 2, 1.0)
    # Wester et al. 2015 ASD: MFCC and cos-phase detectors, each 54-dim (18 static + d + dd),
    # GMM-UBM with 1024 components; a human and a spoof model per feature (4 GMMs); 100 frames/s assumed
    report("Wester 2015 fused GMM ASD 4 x 1024 x 54", gmm_diag_macs(100, 1024, 54) * 4, 1.0)
    # MITLL GMM-MMI (Torres-Carrasquillo 2008): 56-dim SDC at 10 ms, 2048 components; common
    # model fully scored, then top-50 in each of 14 language models
    full = gmm_diag_macs(100, 2048, 56)
    top = 100 * 14 * 50 * 2 * 56
    report("MITLL GMM-MMI 2048 x 56, top-50 x 14", full + top, 1.0, None, f"common {full:.3e} + top-50 {top:.3e}")
    # Hautamaki 2010 JFA: gender-dependent UBM 1024 components; feature dim not given in the
    # paper; 60 (20 MFCC + d + dd) assumed. Per frame: UBM log-likelihoods + first-order stats.
    D = 60
    ubm = gmm_diag_macs(100, 1024, D)
    stats = 100 * 1024 * D  # zeroth/first-order Baum-Welch accumulation without top-N pruning
    report("JFA UBM 1024 x 60 frame-level (assumed D)", ubm + stats, 1.0, None, f"UBM {ubm:.3e} + stats {stats:.3e}")


def lid():
    # SpeechBrain lang-id-voxlingua107-ecapa: ECAPA-TDNN channels 1024 (x4) and 3072, 60 Fbank,
    # 256-d embedding. Counted with WeSpeaker's ECAPA_TDNN_GLOB_c1024 at the same sizes.
    pkg("wespeaker", os.path.join(CODE, "wespeaker", "wespeaker"))
    pkg("wespeaker.models", os.path.join(CODE, "wespeaker", "wespeaker", "models"))
    ecapa = importlib.import_module("wespeaker.models.ecapa_tdnn")
    m = ecapa.ECAPA_TDNN_GLOB_c1024(feat_dim=60, embed_dim=256, pooling_func="ASTP")
    report("ECAPA c1024, 60 Fbank (SpeechBrain VoxLingua107 sizes)", macs(m, torch.zeros(1, 800, 60)), 8.0, params(m))


GROUPS = {"speaker": speaker, "cnns": cnns, "spoof": spoof, "ssl": ssl,
          "gmm": gmm, "lid": lid}

if __name__ == "__main__":
    for g in (sys.argv[1:] or GROUPS):
        print(f"--- {g}")
        GROUPS[g]()
