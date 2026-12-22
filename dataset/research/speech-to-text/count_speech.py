"""Count multiply-accumulates (MACs) for the speech-to-text and keyword rows.

Networks are built without weights and counted with fvcore, which counts one
unit per MAC for conv, linear, matmul, bmm and einsum. FLOP = 2 x MAC.
Recurrent layers are counted with explicit formulas (fvcore skips aten::lstm).
Attention cost grows with utterance length, so for LibriSpeech each model is
counted at two lengths, fitted as a + b*T + c*T^2, and summed over the real
utterance durations in librispeech_stats.json (made by librispeech_stats.py).

Run with the still-image-networks venv:  python -I count_speech.py
Writes count_output.json beside this script and prints one line per model.
"""
import json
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
SRC = os.path.join(HERE, "sources")
OUT = {}


def macs(model, *inputs):
    model.eval()
    fca = FlopCountAnalysis(model, inputs)
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return float(fca.total())


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def report(name, **kw):
    OUT[name] = kw
    s = "  ".join(f"{k}={v:.4e}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items())
    print(f"{name:45s} {s}", flush=True)


_SP = os.path.join(HERE, "librispeech_stats.json")
STATS = json.load(open(_SP)) if os.path.exists(_SP) else {}


def fit_quadratic(f, t1=500, t2=1000, t3=2000):
    """f(T frames at 100 fps) -> MACs. Return coefficients (a, b, c) of a+bT+cT^2."""
    import numpy as np
    xs = [t1, t2, t3]
    ys = [f(t) for t in xs]
    A = np.array([[1, x, x * x] for x in xs], dtype=float)
    return np.linalg.solve(A, np.array(ys))


def per_second_over_set(coef, split, fps=100.0):
    """Sum a + b*T + c*T^2 over the utterances of a LibriSpeech split; divide by audio seconds."""
    a, b, c = coef
    durs = STATS[split]["durations"]
    tot = 0.0
    for d in durs:
        T = d * fps
        tot += a + b * T + c * T * T
    return tot / sum(durs)


# ============================================================ Conformer
class RelPosMHSA(nn.Module):
    """Transformer-XL style relative-position MHSA as in NeMo/ESPnet:
    q,k,v,out projections; a linear on 2T-1 position embeddings; content
    scores (T x T), position scores (T x 2T-1) and the weighted sum (T x T)."""

    def __init__(self, d, h, att_dim=None):
        super().__init__()
        a = att_dim or d
        self.h, self.a = h, a
        self.q = nn.Linear(d, a)
        self.k = nn.Linear(d, a)
        self.v = nn.Linear(d, a)
        self.o = nn.Linear(a, d)
        self.pos = nn.Linear(d, a, bias=False)

    def forward(self, x, pe):
        B, T, _ = x.shape
        h, dk = self.h, self.a // self.h
        q = self.q(x).view(B, T, h, dk).transpose(1, 2)
        k = self.k(x).view(B, T, h, dk).transpose(1, 2)
        v = self.v(x).view(B, T, h, dk).transpose(1, 2)
        p = self.pos(pe).view(1, -1, h, dk).transpose(1, 2)
        ac = torch.matmul(q, k.transpose(-2, -1))
        bd = torch.matmul(q, p.transpose(-2, -1))[..., :T]
        att = torch.softmax(ac + bd, -1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(B, T, self.a)
        return self.o(y)


class ConvModule(nn.Module):
    def __init__(self, d, k, inner=None):
        super().__init__()
        c = inner or d
        self.pw1 = nn.Conv1d(d, 2 * c, 1)
        self.dw = nn.Conv1d(c, c, k, padding=k // 2, groups=c)
        self.pw2 = nn.Conv1d(c, d, 1)

    def forward(self, x):
        y = self.pw1(x.transpose(1, 2))
        y = nn.functional.glu(y, dim=1)
        y = self.dw(y)[..., : x.shape[1]]
        return self.pw2(y).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d, h, k, ff_inner=None, att_dim=None, conv_inner=None):
        super().__init__()
        f = ff_inner or 4 * d
        self.ff1 = nn.Sequential(nn.Linear(d, f), nn.SiLU(), nn.Linear(f, d))
        self.att = RelPosMHSA(d, h, att_dim)
        self.conv = ConvModule(d, k, conv_inner)
        self.ff2 = nn.Sequential(nn.Linear(d, f), nn.SiLU(), nn.Linear(f, d))

    def forward(self, x, pe):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x, pe)
        x = x + self.conv(x)
        return x + 0.5 * self.ff2(x)


class Conv2dSubsampling(nn.Module):
    """Two 3x3 stride-2 conv2d layers with `ch` channels, then a linear to d.
    This is NeMo's 'striding' subsampling and the usual Conformer front."""

    def __init__(self, n_mels, d, ch=None, k=3):
        super().__init__()
        ch = ch or d
        p = k // 2
        self.c1 = nn.Conv2d(1, ch, k, 2, p)
        self.c2 = nn.Conv2d(ch, ch, k, 2, p)
        f = n_mels
        for _ in range(2):
            f = (f + 2 * p - k) // 2 + 1
        self.lin = nn.Linear(ch * f, d)

    def forward(self, x):  # x: B, T, F
        y = self.c2(torch.relu(self.c1(x.unsqueeze(1))))
        B, C, T, F = y.shape
        return self.lin(y.transpose(1, 2).reshape(B, T, C * F))


class ConformerEncoder(nn.Module):
    def __init__(self, n_mels, d, layers, h, k, out_dim=None, sub_ch=None, sub_k=3, **blk):
        super().__init__()
        self.sub = Conv2dSubsampling(n_mels, d, sub_ch, sub_k)
        self.blocks = nn.ModuleList([ConformerBlock(d, h, k, **blk) for _ in range(layers)])
        self.d = d
        self.out = nn.Linear(d, out_dim) if out_dim else None

    def forward(self, x):
        x = self.sub(x)
        T = x.shape[1]
        pe = torch.zeros(1, 2 * T - 1, self.d)
        for b in self.blocks:
            x = b(x, pe)
        return self.out(x) if self.out is not None else x


def lstm_step_macs(n_in, hidden, layers=1, proj=None):
    """MACs of one time step of a unidirectional stacked LSTM (4 gates)."""
    tot = 0
    for i in range(layers):
        nin = n_in if i == 0 else (proj or hidden)
        rec = proj or hidden
        tot += 4 * hidden * (nin + rec)
        if proj:
            tot += hidden * proj
    return tot


def conformer_family():
    # ---- Squeezeformer paper's Conformer-CTC baselines (Table 2): published GFLOPs at 30 s
    ctc = {
        "Conformer-CTC-S (Squeezeformer repro)": dict(d=144, L=16, h=4, pub=26.2, params_pub=8.7),
        "Conformer-CTC-M (Squeezeformer repro)": dict(d=256, L=16, h=4, pub=71.7, params_pub=27.4),
        "Conformer-CTC-L (Squeezeformer repro)": dict(d=512, L=18, h=8, pub=280.6, params_pub=121.5),
    }
    for name, c in ctc.items():
        def f(T, c=c):
            m = ConformerEncoder(80, c["d"], c["L"], c["h"], 31, out_dim=129)
            return macs(m, torch.zeros(1, T, 80))
        m = ConformerEncoder(80, c["d"], c["L"], c["h"], 31, out_dim=129)
        m30 = f(3000)
        coef = fit_quadratic(f)
        report(name, macs_30s=m30, published_GFLOPs_30s=c["pub"], params_M=nparams(m) / 1e6,
               params_pub_M=c["params_pub"],
               clean_mac_per_s=per_second_over_set(coef, "test-clean"),
               other_mac_per_s=per_second_over_set(coef, "test-other"))

    # ---- Gulati et al. 2020 Conformer transducers (Table 1), kernel 32, single-LSTM decoder
    gul = {
        "Conformer (S) transducer": dict(d=144, L=16, h=4, dec=320, pub_params=10.3),
        "Conformer (M) transducer": dict(d=256, L=16, h=4, dec=640, pub_params=30.7),
        "Conformer (L) transducer": dict(d=512, L=17, h=8, dec=640, pub_params=118.8),
    }
    V = 1024  # word-piece vocabulary: not stated in the Conformer paper (assumed)
    for name, c in gul.items():
        def f(T, c=c):
            m = ConformerEncoder(80, c["d"], c["L"], c["h"], 32)
            return macs(m, torch.zeros(1, T, 80))
        enc = ConformerEncoder(80, c["d"], c["L"], c["h"], 32)
        coef = fit_quadratic(f)
        dec = c["dec"]
        # prediction net: embedding (lookup) + one LSTM layer of width dec, per emitted token
        pred_tok = lstm_step_macs(dec, dec)
        # joint: project enc (d->dec) once per frame, pred (dec->dec) per token,
        # and output layer dec->V for every (frame, token) pair visited in greedy search
        joint_frame = c["d"] * dec + dec * V
        joint_tok = dec * dec + dec * V
        dec_params = 4 * dec * (dec + dec) + V * dec + c["d"] * dec + dec * dec + dec * V
        res = {}
        for split in ("test-clean", "test-other"):
            enc_s = per_second_over_set(coef, split)
            frames_s = 25.0
            tok_s = STATS[split]["wordpieces_per_s_est"]
            dec_s = frames_s * joint_frame + tok_s * (pred_tok + joint_tok)
            res[split] = (enc_s, dec_s)
        report(name, enc_params_M=nparams(enc) / 1e6, dec_params_M=dec_params / 1e6,
               pub_params_M=c["pub_params"],
               clean_enc_mac_s=res["test-clean"][0], clean_dec_mac_s=res["test-clean"][1],
               other_enc_mac_s=res["test-other"][0], other_dec_mac_s=res["test-other"][1])

    # ---- NeMo stt_en_conformer_ctc_large: config table d=512, 18 layers, kernel 31, vocab assumed 1024
    def fl(T):
        m = ConformerEncoder(80, 512, 18, 8, 31, out_dim=1025)
        return macs(m, torch.zeros(1, T, 80))
    coef = fit_quadratic(fl)
    m = ConformerEncoder(80, 512, 18, 8, 31, out_dim=1025)
    report("NeMo stt_en_conformer_ctc_large", params_M=nparams(m) / 1e6,
           clean_mac_per_s=per_second_over_set(coef, "test-clean"),
           other_mac_per_s=per_second_over_set(coef, "test-other"),
           coef_a=float(coef[0]), coef_b=float(coef[1]), coef_c=float(coef[2]))

    # ---- Tuske et al. 2021, SWB-2000 conformer encoder: 16 layers, d=384, 6 heads x 128,
    # FF inner 2048, conv inner 1280 (300h value), 5x5 2D conv front 128/256 ch, 80 log-mel
    def ft(T, L=16, att=768, ff=2048):
        m = TuskeEncoder(L, att, ff)
        return macs(m, torch.zeros(1, T, 80))
    coef = fit_quadratic(ft)
    report("Tuske2021 SWB-2k conformer encoder", params_M=nparams(TuskeEncoder(16, 768, 2048)) / 1e6,
           coef_a=float(coef[0]), coef_b=float(coef[1]), coef_c=float(coef[2]))
    coef3 = fit_quadratic(lambda T: ft(T, 12, 576, 1536))
    report("Tuske2021 SWB-300 conformer encoder", params_M=nparams(TuskeEncoder(12, 576, 1536)) / 1e6,
           coef_a=float(coef3[0]), coef_b=float(coef3[1]), coef_c=float(coef3[2]))


class TuskeEncoder(nn.Module):
    def __init__(self, L, att, ff, d=384, conv_inner=1280):
        super().__init__()
        self.c1 = nn.Conv2d(1, 128, 5, 2, 2)
        self.c2 = nn.Conv2d(128, 256, 5, 2, 2)
        self.lin = nn.Linear(256 * 20, d)
        self.blocks = nn.ModuleList([ConformerBlock(d, 6, 32, ff_inner=ff, att_dim=att,
                                                    conv_inner=conv_inner) for _ in range(L)])
        self.d = d

    def forward(self, x):
        y = self.c2(torch.relu(self.c1(x.unsqueeze(1))))
        B, C, T, F = y.shape
        x = self.lin(y.transpose(1, 2).reshape(B, T, C * F))
        pe = torch.zeros(1, 2 * T - 1, self.d)
        for b in self.blocks:
            x = b(x, pe)
        return x


# ============================================================ Jasper family (QuartzNet, Citrinet)
class SepConv(nn.Module):
    def __init__(self, cin, cout, k, stride=1, dil=1, separable=True):
        super().__init__()
        pad = dil * (k - 1) // 2
        if separable:
            self.dw = nn.Conv1d(cin, cin, k, stride, pad, dil, groups=cin, bias=False)
            self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        else:
            self.dw = None
            self.pw = nn.Conv1d(cin, cout, k, stride, pad, dil, bias=False)

    def forward(self, x):
        return self.pw(self.dw(x)) if self.dw is not None else self.pw(x)


class JasperBlock(nn.Module):
    """NeMo JasperBlock: `repeat` sub-blocks of (separable) conv; a residual
    1x1 conv from block input; optional SE (global pool + 2 linears, c/8)."""

    def __init__(self, cin, cout, k, repeat, stride, dil, residual, separable, se, stride_last):
        super().__init__()
        self.subs = nn.ModuleList()
        c = cin
        for i in range(repeat):
            s = stride if ((stride_last and i == repeat - 1) or (not stride_last)) else 1
            if not stride_last and i > 0:
                s = 1  # NeMo applies stride in first sub-block unless stride_last
            self.subs.append(SepConv(c, cout, k, s, dil, separable))
            c = cout
        self.res = nn.Conv1d(cin, cout, 1, stride, bias=False) if residual else None
        self.se = nn.Sequential(nn.Linear(cout, cout // 8), nn.ReLU(), nn.Linear(cout // 8, cout)) if se else None

    def forward(self, x):
        y = x
        for s in self.subs:
            y = torch.relu(s(y))
        if self.se is not None:
            g = torch.sigmoid(self.se(y.mean(-1)))
            y = y * g.unsqueeze(-1)
        if self.res is not None:
            r = self.res(x)
            T = min(r.shape[-1], y.shape[-1])
            y = y[..., :T] + r[..., :T]
        return y


class JasperNet(nn.Module):
    def __init__(self, n_feat, blocks, n_out):
        super().__init__()
        self.blocks = nn.ModuleList()
        c = n_feat
        for b in blocks:
            self.blocks.append(JasperBlock(c, b["filters"], b["kernel"], b["repeat"], b["stride"],
                                           b["dilation"], b["residual"], b["separable"], b["se"],
                                           b["stride_last"]))
            c = b["filters"]
        self.dec = nn.Conv1d(c, n_out, 1)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.dec(x)


def quartznet_blocks():
    import yaml
    cfg = yaml.safe_load(open(os.path.join(SRC, "nemo_configs", "quartznet_15x5.yaml")))
    out = []
    for b in cfg["model"]["encoder"]["jasper"]:
        out.append(dict(filters=b["filters"], kernel=b["kernel"][0], repeat=b["repeat"],
                        stride=b["stride"][0], dilation=b["dilation"][0], residual=b["residual"],
                        separable=bool(b.get("separable")), se=False, stride_last=False))
    return out


def citrinet_blocks(C, enc_final=640):
    """Citrinet BxRxC with K4 layout (Majumdar et al. 2021 Table 2), R=5, SE, strides of 2
    in B1, B7, B14 applied in the last sub-block (NeMo citrinet_512.yaml: stride_last)."""
    k_b1 = [11, 13, 15, 17, 19, 21]
    k_b2 = [13, 15, 17, 19, 21, 23, 25]
    k_b3 = [25, 27, 29, 31, 33, 35, 37, 39]
    blocks = [dict(filters=C, kernel=5, repeat=1, stride=1, dilation=1, residual=False,
                   separable=True, se=True, stride_last=False)]
    for ks in (k_b1, k_b2, k_b3):
        for i, k in enumerate(ks):
            blocks.append(dict(filters=C, kernel=k, repeat=5, stride=2 if i == 0 else 1, dilation=1,
                               residual=True, separable=True, se=True, stride_last=True))
    blocks.append(dict(filters=enc_final, kernel=41, repeat=1, stride=1, dilation=1, residual=False,
                       separable=True, se=True, stride_last=False))
    return blocks


def jasper_family():
    T30 = 3000
    qn = JasperNet(64, quartznet_blocks(), 29)
    m30 = macs(qn, torch.zeros(1, 64, T30))
    report("QuartzNet 15x5", macs_30s=m30, mac_per_s=m30 / 30, params_M=nparams(qn) / 1e6,
           published_GFLOPs_30s=55.7, params_pub_M=18.9)
    for C, pub, pp in ((256, 16.8, 9.8), (512, 63.1, 36.5), (1024, 246.3, 142.0)):
        enc_final = 640 if C < 1024 else 1024
        net = JasperNet(80, citrinet_blocks(C, enc_final), 257)
        m30 = macs(net, torch.zeros(1, 80, T30))
        report(f"Citrinet-{C}", macs_30s=m30, mac_per_s=m30 / 30, params_M=nparams(net) / 1e6,
               published_GFLOPs_30s=pub, params_pub_M=pp)


# ============================================================ Whisper
def whisper_family():
    from transformers import WhisperConfig, WhisperModel
    tok_stats = STATS["whisper_tokens"]
    names = ["tiny.en", "tiny", "base.en", "small.en", "medium.en", "large-v2"]
    for n in names:
        cfg = WhisperConfig.from_json_file(os.path.join(SRC, "hf_configs", f"openai_whisper-{n}.config.json"))
        cfg._attn_implementation = "eager"
        model = WhisperModel(cfg).eval()
        enc = model.encoder
        enc_m = macs(enc, torch.zeros(1, cfg.num_mel_bins, 3000))
        d, L, V = cfg.d_model, cfg.decoder_layers, cfg.vocab_size
        ff = cfg.decoder_ffn_dim
        S = 1500
        cross_kv = L * 2 * d * d * S  # cross-attention keys and values, once per utterance

        def tok_cost(pos):
            per_layer = 4 * d * d + 2 * d * d + 2 * d * ff + 2 * d * (pos + 1) + 2 * d * S
            return L * per_layer + d * V

        # check the per-token formula against fvcore on a no-cache decoder pass of 20 tokens
        dec = model.decoder
        n_chk = 20
        fv = macs(dec, torch.zeros(1, n_chk, dtype=torch.long), None, torch.zeros(1, S, d))
        form = sum(tok_cost(p) - d * V for p in range(n_chk)) + cross_kv
        # (decoder module has no LM head; formula minus logits; attention over pos+1 keys
        #  with causal masking is computed in full by eager attention, so fvcore sees n^2)
        form_full = form + L * 2 * d * (n_chk * n_chk - sum(p + 1 for p in range(n_chk)))
        res = dict(enc_macs_30s_window=enc_m, enc_params_M=nparams(enc) / 1e6,
                   dec_params_M=nparams(dec) / 1e6, cross_kv_macs=float(cross_kv),
                   dec_check_fvcore=fv, dec_check_formula=float(form_full))
        prompt = 2 if n.endswith(".en") else 4  # <|startoftranscript|>[<|en|><|transcribe|>]<|notimestamps|>
        for split in ("test-clean", "test-other"):
            durs = STATS[split]["durations"]
            toks = tok_stats["en" if n.endswith(".en") else "multi"][split]
            tot_enc = len(durs) * (enc_m + cross_kv)
            tot_dec = 0.0
            for t in toks:
                n_proc = prompt + t + 1  # prompt, text tokens, end-of-text
                tot_dec += sum(tok_cost(p) for p in range(n_proc))
            secs = sum(durs)
            res[f"{split}_enc_mac_s"] = tot_enc / secs
            res[f"{split}_dec_mac_s_greedy"] = tot_dec / secs
            res[f"{split}_tok_per_s"] = sum(toks) / secs
            res[f"{split}_mean_tok_cost"] = tot_dec / sum(prompt + t + 1 for t in toks)
        res["mean_tok_cost_at_pos30"] = float(tok_cost(30))
        report(f"Whisper {n}", **res)


# ============================================================ wav2vec 2.0
def wav2vec_family():
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
    for n in ("base-960h", "large-960h-lv60-self"):
        cfg = Wav2Vec2Config.from_json_file(os.path.join(SRC, "hf_configs", f"facebook_wav2vec2-{n}.config.json"))
        cfg._attn_implementation = "eager"
        m = Wav2Vec2ForCTC(cfg).eval()

        def f(T, m=m):  # T in 10 ms units -> samples
            return macs(m, torch.zeros(1, int(T * 160)))
        coef = fit_quadratic(f, 300, 600, 1200)
        report(f"wav2vec2 {n}", params_M=nparams(m) / 1e6, macs_10s=f(1000),
               clean_mac_per_s=per_second_over_set(coef, "test-clean"),
               other_mac_per_s=per_second_over_set(coef, "test-other"))


# ============================================================ keyword spotting
def kws_family():
    # Hello Edge DS-CNN (Zhang et al. 2017, Table 7): 10 MFCC x 49 frames
    def dscnn(C, first_stride_f, n_dsc, strides):
        layers = [nn.Conv2d(1, C, (10, 4), (2, first_stride_f), (5, 1))]
        for s in strides:
            layers += [nn.Conv2d(C, C, 3, s, 1, groups=C), nn.Conv2d(C, C, 1)]
        net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(C, 12))
        return net
    x = torch.zeros(1, 1, 49, 10)
    for name, C, sf, strides, pub in (("DS-CNN (S)", 64, 2, [1, 1, 1, 1], 5.4e6),
                                       ("DS-CNN (M)", 172, 1, [2, 1, 1, 1], 19.8e6),
                                       ("DS-CNN (L)", 276, 1, [2, 1, 1, 1, 1], 56.9e6)):
        n = dscnn(C, sf, len(strides), strides)
        report(name, macs=macs(n, x), params=nparams(n), published_ops=pub)
    # Hello Edge DNN S: FC(144)x3 on 10 MFCC x 25 frames (stride 40 ms)
    dnn = nn.Sequential(nn.Linear(250, 144), nn.Linear(144, 144), nn.Linear(144, 144), nn.Linear(144, 12))
    report("Hello Edge DNN (S)", macs=macs(dnn, torch.zeros(1, 250)), params=nparams(dnn), published_ops=158.8e3)

    # BC-ResNet (official code); SubSpectralNorm stubbed (normalisation, no MACs)
    stub = types.ModuleType("subspectralnorm")

    class SubSpectralNorm(nn.Module):
        def __init__(self, c, s):
            super().__init__()

        def forward(self, x):
            return x
    stub.SubSpectralNorm = SubSpectralNorm
    sys.modules["subspectralnorm"] = stub
    sys.path.insert(0, os.path.join(SRC, "bcresnet"))
    from bcresnet import BCResNets
    for tau, pub in ((1, 3.1e6), (1.5, 5.5e6), (2, 8.5e6), (3, 16.2e6), (6, 53.1e6), (8, 89.1e6)):
        net = BCResNets(int(tau * 8))
        report(f"BC-ResNet-{tau}", macs=macs(net, torch.zeros(1, 1, 40, 101)), params=nparams(net),
               published_mult=pub)

    # AST on Speech Commands V2 (config of MIT/ast-finetuned-speech-commands-v2)
    from transformers import ASTConfig, ASTForAudioClassification
    cfg = ASTConfig.from_json_file(os.path.join(SRC, "hf_configs", "MIT_ast-finetuned-speech-commands-v2.config.json"))
    cfg._attn_implementation = "eager"
    m = ASTForAudioClassification(cfg).eval()
    report("AST (Speech Commands V2)", macs=macs(m, torch.zeros(1, cfg.max_length, cfg.num_mel_bins)),
           params=nparams(m), max_length=cfg.max_length)

    # deepmorse-decoder (SimpleHTR layout): 128x32 image, 5 conv layers, 2-layer BiLSTM 256
    feats = [1, 32, 64, 128, 128, 256]
    ks = [5, 5, 3, 3, 3]
    pools = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 2)]
    layers = []
    for i in range(5):
        layers += [nn.Conv2d(feats[i], feats[i + 1], ks[i], 1, ks[i] // 2), nn.MaxPool2d(pools[i])]
    cnn = nn.Sequential(*layers)
    cm = macs(cnn, torch.zeros(1, 1, 128, 32))
    out = cnn(torch.zeros(1, 1, 128, 32))
    T = out.shape[2]
    # TF bidirectional_dynamic_rnn with a 2-layer stacked cell in each direction
    lstm = 2 * T * (4 * 256 * (256 + 256) + 4 * 256 * (256 + 256))
    proj = T * 512 * 81
    report("deepmorse CNN-LSTM-CTC", conv_macs=cm, lstm_macs=float(lstm), proj_macs=float(proj),
           total_macs=cm + lstm + proj, out_shape=str(tuple(out.shape)))


if __name__ == "__main__":
    which = sys.argv[1:] or ["conformer", "jasper", "whisper", "wav2vec", "kws"]
    path = os.path.join(HERE, "count_output.json")
    if os.path.exists(path):
        OUT.update(json.load(open(path)))
    for w in which:
        {"conformer": conformer_family, "jasper": jasper_family, "whisper": whisper_family,
         "wav2vec": wav2vec_family, "kws": kws_family}[w]()
        json.dump(OUT, open(path, "w"), indent=1)
