"""Count multiply-accumulates (MACs) per forward pass for the games-from-the-screen rows.

Networks are rebuilt from the papers and code listed in games.md, without weights.
Conv and linear layers are counted with fvcore (which reports one unit per MAC).
LSTMs, ConvLSTMs, attention and other recurrent parts are counted analytically below.
FLOP = 2 x MAC. Run with the still-image-networks venv:
  .venv/bin/python -I count_games.py
"""
import json
import math
import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis

torch.set_grad_enabled(False)


def fv(model, *inputs):
    model.eval()
    f = FlopCountAnalysis(model, inputs)
    f.unsupported_ops_warnings(False)
    f.uncalled_modules_warnings(False)
    return int(f.total())


def params(model):
    return sum(p.numel() for p in model.parameters())


def lstm_macs(inp, hid):
    return 4 * hid * (inp + hid)


out = {}

# ---------------------------------------------------------------- DQN family
class DQNTorso(nn.Module):
    def __init__(self, cin=4, c=(32, 64, 64)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, c[0], 8, 4), nn.ReLU(),
            nn.Conv2d(c[0], c[1], 4, 2), nn.ReLU(),
            nn.Conv2d(c[1], c[2], 3, 1), nn.ReLU(), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class DQN(nn.Module):
    def __init__(self, cin=4, c=(32, 64, 64), fc=512, nact=18):
        super().__init__()
        self.t = DQNTorso(cin, c)
        self.fc = nn.Linear(c[2] * 7 * 7, fc)
        self.o = nn.Linear(fc, nact)

    def forward(self, x):
        return self.o(torch.relu(self.fc(self.t(x))))


x84x4 = torch.zeros(1, 4, 84, 84)
m = DQN()
out["dqn_nature"] = dict(macs=fv(m, x84x4), params=params(m))
for name, c, fc in [("distill_net1", (16, 32, 32), 256), ("distill_net2", (16, 16, 16), 128),
                    ("distill_net3", (16, 16, 16), 64)]:
    m = DQN(c=c, fc=fc)
    out[name] = dict(macs=fv(m, x84x4), params=params(m))
# parameter check against Rusu et al. Table A1 (output "up to 18")
for nact in (3, 4, 6, 18):
    out[f"distill_net3_params_nact{nact}"] = params(DQN(c=(16, 16, 16), fc=64, nact=nact))
    out[f"dqn_params_nact{nact}"] = params(DQN(nact=nact))


class Dueling(nn.Module):
    """DQN torso + dueling streams of 512 (Wang et al. 2016); atoms>1 gives Rainbow's distributional head."""
    def __init__(self, nact=18, atoms=1):
        super().__init__()
        self.t = DQNTorso()
        self.v1 = nn.Linear(3136, 512); self.v2 = nn.Linear(512, atoms)
        self.a1 = nn.Linear(3136, 512); self.a2 = nn.Linear(512, nact * atoms)

    def forward(self, x):
        h = self.t(x)
        return self.v2(torch.relu(self.v1(h))), self.a2(torch.relu(self.a1(h)))


m = Dueling()
out["apex_dueling"] = dict(macs=fv(m, x84x4), params=params(m))
m = Dueling(atoms=51)
out["rainbow"] = dict(macs=fv(m, x84x4), params=params(m))

# ------------------------------------------------------------ IMPALA (Espeholt et al. 2018)
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, 1, 1); self.c2 = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return x + self.c2(torch.relu(self.c1(torch.relu(x))))


class ImpalaStack(nn.Module):
    def __init__(self, cin, c, nblock=2):
        super().__init__()
        self.conv = nn.Conv2d(cin, c, 3, 1, 1)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.blocks = nn.Sequential(*[ResBlock(c) for _ in range(nblock)])

    def forward(self, x):
        return self.blocks(self.pool(self.conv(x)))


class ImpalaCNN(nn.Module):
    def __init__(self, cin, chans=(16, 32, 32)):
        super().__init__()
        layers, c0 = [], cin
        for c in chans:
            layers.append(ImpalaStack(c0, c)); c0 = c
        self.net = nn.Sequential(*layers, nn.ReLU(), nn.Flatten())

    def forward(self, x):
        return self.net(x)


def flat_dim(model, x):
    return model(x).shape[1]


# Atari: 84x84x4 stacked grey frames, FC 256, policy 18 + baseline 1, no LSTM (paper Section 5.3 / App. G)
cnn = ImpalaCNN(4)
d = flat_dim(cnn, x84x4)
head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 19))
out["impala_deep_atari"] = dict(macs=fv(cnn, x84x4) + fv(head, torch.zeros(1, d)),
                                params=params(cnn) + params(head), flat=d)
# DMLab: 96 wide x 72 high RGB, FC 256, LSTM 256 (inputs FC256 + reward 1 + action one-hot 9 + language LSTM 64)
xdm = torch.zeros(1, 3, 72, 96)
cnn = ImpalaCNN(3)
d = flat_dim(cnn, xdm)
fc = nn.Linear(d, 256)
lstm_in = 256 + 1 + 9 + 64
heads = nn.Linear(256, 9 + 1)
lang = lstm_macs(20, 64)  # language LSTM 64 on 20-dim word embeddings, once per word, counted per step as an upper figure
out["impala_deep_dmlab"] = dict(
    macs=fv(cnn, xdm) + fv(fc, torch.zeros(1, d)) + lstm_macs(lstm_in, 256) + fv(heads, torch.zeros(1, 256)) + lang,
    vision_macs=fv(cnn, xdm) + fv(fc, torch.zeros(1, d)),
    params=params(cnn) + params(fc) + params(heads) + 4 * 256 * (lstm_in + 256 + 1), flat=d)

# ------------------------------------------------------------ R2D2 / Agent57 (NGU Fig. 17, Agent57 Fig. 10)
x84x1 = torch.zeros(1, 1, 84, 84)
torso = DQNTorso(cin=1)
torso_macs = fv(torso, x84x1)
fc512 = 3136 * 512
duel_heads = 512 * 512 * 2 + 512 * 1 + 512 * 18
r2d2_lstm_in = 512 + 18 + 1 + 1 + 1          # a_{t-1} one-hot, r^e, r^i, beta
r2d2 = torso_macs + fc512 + lstm_macs(r2d2_lstm_in, 512) + duel_heads
out["r2d2"] = dict(macs=r2d2, torso_macs=torso_macs)
a57_lstm_in = 512 + 18 + 1 + 1 + 32            # j one-hot over 32 mixtures
a57_q = torso_macs + fc512 + lstm_macs(a57_lstm_in, 512) + duel_heads
embed = torso_macs + 3136 * 32                 # NGU embedding network f(x_t), Fig. 15 (inverse-dynamics head not needed when acting)
rnd = 2 * (torso_macs + 3136 * 128)            # RND target and predictor, Fig. 16
knn = 5000 * 32                                # distances to episodic memory (capacity 5,000 x 32), NGU Table 5/7
out["agent57"] = dict(macs=2 * a57_q + embed + rnd + knn, q_nets=2 * a57_q, embed=embed, rnd=rnd, knn=knn)

# ------------------------------------------------------------ BBF (Schwarzer et al. 2023; BBF.gin + spr_networks.py)
cnn = ImpalaCNN(4, chans=(64, 128, 128))
d = flat_dim(cnn, x84x4)
proj = nn.Linear(d, 2048)
headA = nn.Linear(2048, 18 * 51); headV = nn.Linear(2048, 51)
macs = fv(cnn, x84x4) + fv(proj, torch.zeros(1, d)) + fv(headA, torch.zeros(1, 2048)) + fv(headV, torch.zeros(1, 2048))
out["bbf"] = dict(macs=macs, flat=d,
                  params=params(cnn) + params(proj) + params(headA) + params(headV))

# ------------------------------------------------------------ Arnold (Lample & Chaplot 2017; glample/Arnold code)
x = torch.zeros(1, 3, 60, 108)
conv = nn.Sequential(nn.Conv2d(3, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Flatten())
d = flat_dim(conv, x)
nact = 54  # upper figure; Q output size is negligible
action_net = fv(conv, x) + lstm_macs(d, 512) + 512 * nact + d * 512 + 512 * 1  # LSTM + Q head + game-feature head (enemy)
xn = torch.zeros(1, 12, 60, 108)
convn = nn.Sequential(nn.Conv2d(12, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Flatten())
nav_net = fv(convn, xn) + d * 512 + 512 * 3
out["arnold"] = dict(macs=action_net + nav_net, action_net=action_net, nav_net=nav_net, flat=d,
                     action_conv=fv(conv, x))

# ------------------------------------------------------------ FTW (Jaderberg et al. 2019, Fig. S10), strides assumed 4,2,1,1
class FTWVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 8, 4); self.c2 = nn.Conv2d(32, 64, 4, 2)
        self.c3 = nn.Conv2d(64, 64, 3, 1, 1); self.c4 = nn.Conv2d(64, 64, 3, 1, 1)
        self.fc = nn.Linear(64 * 9 * 9, 256)

    def forward(self, x):
        h = torch.relu(self.c2(torch.relu(self.c1(x))))
        h = h + self.c3(h)
        h = h + self.c4(torch.relu(h))
        return self.fc(torch.relu(h).flatten(1))


m = FTWVision()
vis = fv(m, torch.zeros(1, 3, 84, 84))
# recurrent part, estimated: two variational units, each an LSTM of 256 with an assumed 600-wide input
# (256 visual + action/reward + 2 x 32-wide DNC reads + z), plus two 256->256 mean/sd layers each;
# DNC read over 450 slots of 32; policy: 6 heads of (512 -> 256 -> <=5); baseline 512->256->1
vu = lstm_macs(600, 256) + 2 * 256 * 256
dnc = 450 * 32 * 2
policy = 6 * (512 * 256 + 256 * 5) + (512 * 256 + 256)
out["ftw"] = dict(macs=vis + 2 * vu + dnc + policy, vision=vis, recurrent_and_heads=2 * vu + dnc + policy)

# ------------------------------------------------------------ CS:GO (Pearce & Zhu 2021; dm_train_model.py)
import timm
eff = timm.create_model("efficientnet_b0", pretrained=False, features_only=True, out_indices=(3,))
# out_indices=(3,) in timm = output of blocks[4] (112 channels, stride 16): stem + first five block groups,
# matching the paper's "first six residual stages ... 18x10x112"
xc = torch.zeros(1, 3, 150, 280)
feat = eff(xc)[0]
eff_macs = fv(eff, xc)
H, W, C = feat.shape[2], feat.shape[3], feat.shape[1]
Ho, Wo = H - 2, W - 2          # Keras ConvLSTM2D default padding 'valid'
convlstm = Ho * Wo * 4 * 256 * (C + 256) * 9
dense = Ho * Wo * 256 * (11 + 2 + 23 + 15 + 1)
out["csgo"] = dict(macs=eff_macs + convlstm + dense, trunk=eff_macs, convlstm=convlstm, dense=dense,
                   feat_shape=[C, H, W])

# ------------------------------------------------------------ GT7 (Vasco et al. 2024, Table 2), policy only
class GT7(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(), nn.Conv2d(256, 512, 4, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(8192, 128), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(145, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(),
                                 nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(),
                                 nn.Linear(2048, 4))

    def forward(self, img, prop):
        return self.mlp(torch.cat([self.cnn(img), prop], 1))


m = GT7()
img, prop = torch.zeros(1, 3, 64, 64), torch.zeros(1, 17)
out["gt7"] = dict(macs=fv(m, img, prop), vision=fv(m.cnn, img), params=params(m))

# ------------------------------------------------------------ Linesight (iqn.py, config.py)
img_head = nn.Sequential(nn.Conv2d(1, 16, 4, 2), nn.LeakyReLU(), nn.Conv2d(16, 32, 4, 2), nn.LeakyReLU(),
                         nn.Conv2d(32, 64, 3, 2), nn.LeakyReLU(), nn.Conv2d(64, 32, 3, 1), nn.LeakyReLU(), nn.Flatten())
xl = torch.zeros(1, 1, 120, 160)
d = flat_dim(img_head, xl)
fdim = 27 + 3 * 40 + 4 * 5 + 4 * 4 + 1
float_ext = fdim * 256 + 256 * 256
dense_in = d + 256
nq = 32  # iqn_k quantiles at inference (infer_network)
per_q = 64 * dense_in + dense_in * 512 + 512 * 12 + dense_in * 512 + 512 * 1
out["linesight"] = dict(macs=fv(img_head, xl) + float_ext + nq * per_q, conv=fv(img_head, xl),
                        float_ext=float_ext, quantile_part=nq * per_q, conv_out=d, float_dim=fdim)

# ------------------------------------------------------------ VPT 2x (2x.model args, impala_cnn.py, policy.py, util.py)
cnn = ImpalaCNN(3, chans=(128, 256, 256))
xv = torch.zeros(1, 3, 128, 128)
d = flat_dim(cnn, xv)
hid = 2048
img_dense = d * 256 + 256 * hid
mem = 256
xf_block = 4 * hid * hid + 2 * mem * hid + 2 * hid * (4 * hid)   # qkvo, attention over 256 cached steps, MLP x4
heads = hid * hid + hid * (8641 + 121) + hid * 1                 # lastlayer, action heads, value head
vpt = fv(cnn, xv) + img_dense + 4 * xf_block + heads
out["vpt_2x"] = dict(macs=vpt, cnn=fv(cnn, xv), img_dense=img_dense, transformer=4 * xf_block, heads=heads, flat=d,
                     params=params(cnn) + d * 256 + 256 * hid + 4 * (4 * hid * hid + 8 * hid * hid) + hid * hid + hid * 8763)

# ------------------------------------------------------------ Multi-Game Decision Transformer (mixed), analytic
L, dm, tok_step, window = 10, 1280, 39, 156
per_tok = L * 12 * dm * dm
patch = 36 * 196 * dm
attn_cached = L * tok_step * 2 * window * dm
out["mgdt_200m"] = dict(macs_cached=tok_step * per_tok + patch + attn_cached,
                        macs_full_window=window * per_tok + 4 * patch + L * 2 * window * window * dm)

# ------------------------------------------------------------ Six neurons (mixed), per DRSC iteration
pix, D = 70 * 80, 50
out["six_neurons"] = dict(ops_per_drsc_iteration=pix * D + pix, network_macs=D * 18)

for k, v in out.items():
    print(k, json.dumps(v))
json.dump(out, open(__file__.replace("count_games.py", "counts.json"), "w"), indent=1)
