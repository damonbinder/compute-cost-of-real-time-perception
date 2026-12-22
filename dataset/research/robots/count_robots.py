"""Compute counts for the robot rows in robots.md.

Convention: FLOP = 2 x multiply-accumulates (MACs). Only convolutions, linear layers,
matrix products and attention products are counted. Normalisation, activations, pooling and
element-wise operations are not counted.

Networks are built without weights. torchvision/timm networks are counted with fvcore on an
input of the deployed shape; the small networks are counted by hand from the published layer
tables. Run with the still-image-networks venv:
    .venv/bin/python count_robots.py
Writes counts.json beside this file.
"""
import json, math, os, sys
os.environ.setdefault("TIMM_FUSED_ATTN", "0")      # use explicit q@k so fvcore sees attention
import torch, torch.nn as nn
import torchvision, timm
from fvcore.nn import FlopCountAnalysis

torch.set_grad_enabled(False)
KEEP = ("conv", "linear", "addmm", "matmul", "bmm", "einsum", "mm", "baddbmm")


def macs(model, *inputs):
    """Multiply-accumulates of conv/linear/matmul ops only (fvcore reports MACs as 'flops')."""
    model.eval()
    fa = FlopCountAnalysis(model, inputs)
    fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
    return sum(v for k, v in fa.by_operator().items() if any(s in k for s in KEEP))


def conv_macs(h_out, w_out, c_out, c_in, k_h, k_w=None):
    k_w = k_h if k_w is None else k_w
    return h_out * w_out * c_out * c_in * k_h * k_w


def lin(*dims):
    return sum(a * b for a, b in zip(dims[:-1], dims[1:]))


def gru(inp, hid):
    return 3 * (inp * hid + hid * hid)


def lstm(inp, hid):
    return 4 * (inp * hid + hid * hid)


def resnet_trunk(name, h, w):
    """torchvision ResNet without avgpool/fc, as used by ACT, ALOHA Unleashed, Diffusion Policy."""
    m = getattr(torchvision.models, name)(weights=None)
    trunk = nn.Sequential(*list(m.children())[:-2])
    return macs(trunk, torch.zeros(1, 3, h, w))


def timm_features(name, h, w, **kw):
    m = timm.create_model(name, pretrained=False, num_classes=0, **kw)
    return macs(m, torch.zeros(1, 3, h, w))


def transformer_encoder(n_tok, d, ff, layers):
    per = n_tok * (4 * d * d + 2 * d * ff) + 2 * n_tok * n_tok * d
    return layers * per


def detr_decoder(n_q, n_mem, d, ff, layers, kv_on_memory=True):
    """DETR/ACT decoder layer: self-attention over queries, cross-attention to memory, FFN.
    K and V projections of the memory are recomputed in every layer (as DETR does)."""
    self_attn = n_q * 4 * d * d + 2 * n_q * n_q * d
    cross = n_q * 2 * d * d + 2 * n_q * n_mem * d + (n_mem * 2 * d * d if kv_on_memory else 0)
    ffn = n_q * 2 * d * ff
    return layers * (self_attn + cross + ffn)


R = {}

# ---------------------------------------------------------------- Levine et al. 2016 visuomotor
# Fig. 2 / Sec. 5.1: 240x240x3 -> conv 7x7 s2 64 -> conv 5x5 32 -> conv 5x5 32 (109x109)
# -> spatial softmax (32 points = 64 numbers) + 32-d configuration -> FC 40 -> FC 40 -> 7 torques. 20 Hz.
c1 = conv_macs(117, 117, 64, 3, 7); c2 = conv_macs(113, 113, 32, 64, 5); c3 = conv_macs(109, 109, 32, 32, 5)
expect = 2 * 32 * 109 * 109          # expected-position layer: fixed linear map, x and y per channel
fc = lin(64 + 32, 40, 40, 7)
R["levine2016_visuomotor"] = dict(conv=c1 + c2 + c3, expected_position=expect, fc=fc,
                                  conv_params=64*3*49 + 32*64*25 + 32*32*25,
                                  macs_per_pass=c1 + c2 + c3 + expect + fc, passes_per_s=20)

# ---------------------------------------------------------------- Levine et al. 2016 grasping CNN + CEM
# Fig. 4: I0 and It (472x472x3 each, concatenated as 6 channels) -> conv 6x6 s2 64 -> maxpool 3
# -> 6 x conv 5x5 64 -> maxpool 3 -> + tiled FC(64) of motor command -> 6 x conv 3x3 64 -> maxpool 2
# -> 3 x conv 3x3 64 -> FC 64 -> FC 64 -> sigmoid. CEM: N=64 samples, 3 iterations. 2-5 Hz.
# Padding and pool strides are not published: SAME padding and stride = pool size assumed.
s = math.ceil(472 / 2)                       # 236
pre = conv_macs(s, s, 64, 6, 6)
s1 = math.ceil(s / 3)                        # 79
pre += 6 * conv_macs(s1, s1, 64, 64, 5)
s2 = math.ceil(s1 / 3)                       # 27
post = 6 * conv_macs(s2, s2, 64, 64, 3)
s3 = math.ceil(s2 / 2)                       # 14
post += 3 * conv_macs(s3, s3, 64, 64, 3) + lin(s3 * s3 * 64, 64, 64, 1) + lin(5, 64)
n_eval = 64 * 3
R["levine2016_grasp"] = dict(image_tower_once=pre, per_candidate=post, candidates_per_step=n_eval,
                             macs_per_pass=pre + n_eval * post,
                             macs_if_whole_net_per_candidate=n_eval * (pre + post),
                             passes_per_s=3.5)

# ---------------------------------------------------------------- QT-Opt (Kalashnikov et al. 2018), per pass only
# Fig. 13: 472x472x3 -> Conv(64,6,2) -> MaxPool(3) -> 6 x Conv(64,5,1) -> MaxPool(3) -> +action
# -> 6 x Conv(64,3,1) -> MaxPool(2) -> 3 x Conv(64,3,1) -> FC64 -> FC64. CEM 64 samples x 2 iterations.
pre_q = conv_macs(s, s, 64, 3, 6) + 6 * conv_macs(s1, s1, 64, 64, 5)
R["qtopt_per_step"] = dict(image_tower_once=pre_q, per_candidate=post, candidates=128,
                           macs_per_step=pre_q + 128 * post)

# ---------------------------------------------------------------- Dex-Net 2.0 GQ-CNN, per grasp plan only
gq = conv_macs(32, 32, 64, 1, 7) + conv_macs(32, 32, 64, 64, 5) + 2 * conv_macs(16, 16, 64, 64, 3) \
     + lin(16 * 16 * 64, 1024) + lin(1, 16) + lin(1024 + 16, 1024, 2)
R["dexnet2_per_grasp_plan"] = dict(gqcnn_macs=gq, candidates=1000, macs_per_plan=1000 * gq)


# ---------------------------------------------------------------- Dactyl vision (OpenAI 2018), Table 12
class Block(nn.Module):
    def __init__(s_, cin, cout, stride):
        super().__init__()
        s_.c1 = nn.Conv2d(cin, cout, 3, stride, 1); s_.c2 = nn.Conv2d(cout, cout, 3, 1, 1)
        s_.sc = nn.Conv2d(cin, cout, 1, stride) if (stride != 1 or cin != cout) else nn.Identity()
    def forward(s_, x):
        return torch.relu(s_.c2(torch.relu(s_.c1(x))) + s_.sc(x))

def stage(cin, cout, n):
    return [Block(cin, cout, 3)] + [Block(cout, cout, 1) for _ in range(n - 1)]

tower = nn.Sequential(nn.Conv2d(3, 32, 5), nn.ReLU(), nn.Conv2d(32, 32, 3), nn.ReLU(), nn.MaxPool2d(3, 3),
                      *stage(32, 16, 1), *stage(16, 32, 2), *stage(32, 64, 2), *stage(64, 64, 2))
t = macs(tower, torch.zeros(1, 3, 200, 200))
head = lin(3 * 64 * 2, 128, 7)                       # spatial softmax gives 2 numbers per channel
policy = lin(22, 1024) + lstm(1024, 512) + lin(512, 20 * 11)   # 20 actuators, 11 discrete bins each
R["dactyl_vision"] = dict(tower_macs_per_camera=t, cameras=3, head=head, policy=policy,
                          vision_macs_per_pass=3 * t + head, macs_per_pass=3 * t + head + policy,
                          passes_per_s=12)


# ---------------------------------------------------------------- TossingBot (Zeng et al. 2019), Sec. IV
class RB(nn.Module):
    def __init__(s_, cin, c):
        super().__init__()
        s_.a = nn.Conv2d(cin, c, 3, 1, 1); s_.b = nn.Conv2d(c, c, 3, 1, 1)
        s_.sc = nn.Conv2d(cin, c, 1) if cin != c else nn.Identity()
    def forward(s_, x):
        return torch.relu(s_.b(torch.relu(s_.a(x))) + s_.sc(x))

percep = nn.Sequential(nn.Conv2d(4, 64, 3, 1, 1), nn.MaxPool2d(3, 2, 1), RB(64, 128), nn.MaxPool2d(3, 2, 1),
                       RB(128, 256), RB(256, 512))
def branch(out_c):
    return nn.Sequential(RB(512 + 128, 256), RB(256, 128), nn.Upsample(scale_factor=2, mode="bilinear"),
                         RB(128, 64), nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(64, out_c, 1))
p = macs(percep, torch.zeros(1, 4, 180, 140))
feat_hw = percep(torch.zeros(1, 4, 180, 140)).shape[-2:]
g = macs(branch(2), torch.zeros(1, 640, *feat_hw))
th = macs(branch(1), torch.zeros(1, 640, *feat_hw))
R["tossingbot"] = dict(perception=p, grasp=g, throw=th, feature_map=list(feat_hw), rotations=16,
                       macs_per_pass=16 * (p + g + th), passes_per_s=608 / 3600)

# ---------------------------------------------------------------- ACT on ALOHA (Zhao et al. 2023)
r18_480 = resnet_trunk("resnet18", 480, 640)
d, ff = 512, 3200
def act(cams, n_q, out_dim, n_extra=2):
    n_tok = cams * 300 + n_extra                         # 15x20 feature map per camera + latent + joints
    parts = dict(backbones=cams * r18_480, input_proj=cams * 300 * 512 * d + lin(14, d),
                 encoder=transformer_encoder(n_tok, d, ff, 4), decoder=detr_decoder(n_q, n_tok, d, ff, 7),
                 head=n_q * d * out_dim)
    parts["total"] = sum(parts.values())
    return parts
R["act_aloha"] = dict(**act(4, 100, 14), resnet18_480x640=r18_480, passes_per_s=50)
R["mobile_aloha_act"] = dict(**act(3, 45, 16), passes_per_s=50 / 32)

# ---------------------------------------------------------------- Diffusion Policy (Chi et al. 2023), CNN variant
class CRB(nn.Module):
    """ConditionalResidualBlock1D from diffusion_policy (FiLM scale+bias)."""
    def __init__(s_, cin, cout, cond, k=5):
        super().__init__()
        s_.c1 = nn.Conv1d(cin, cout, k, padding=k // 2); s_.c2 = nn.Conv1d(cout, cout, k, padding=k // 2)
        s_.film = nn.Linear(cond, 2 * cout)
        s_.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        s_.cout = cout
    def forward(s_, x, c):
        e = s_.film(c).view(x.shape[0], 2, s_.cout, 1)
        o = e[:, 0] * s_.c1(x) + e[:, 1]
        return s_.c2(o) + s_.res(x)

class Unet1D(nn.Module):
    def __init__(s_, act_dim, gcond, dims=(256, 512, 1024), k=5, dsed=128):
        super().__init__()
        s_.temb = nn.Sequential(nn.Linear(dsed, 4 * dsed), nn.Mish(), nn.Linear(4 * dsed, dsed))
        cond = dsed + gcond
        alld = [act_dim] + list(dims); io = list(zip(alld[:-1], alld[1:]))
        s_.down = nn.ModuleList(); s_.ds = nn.ModuleList()
        for i, (a, b) in enumerate(io):
            s_.down.append(nn.ModuleList([CRB(a, b, cond, k), CRB(b, b, cond, k)]))
            s_.ds.append(nn.Conv1d(b, b, 3, 2, 1) if i < len(io) - 1 else nn.Identity())
        s_.mid = nn.ModuleList([CRB(dims[-1], dims[-1], cond, k), CRB(dims[-1], dims[-1], cond, k)])
        s_.up = nn.ModuleList(); s_.us = nn.ModuleList()
        for (a, b) in reversed(io[1:]):
            s_.up.append(nn.ModuleList([CRB(2 * b, a, cond, k), CRB(a, a, cond, k)]))
            s_.us.append(nn.ConvTranspose1d(a, a, 4, 2, 1))
        s_.final = nn.Sequential(nn.Conv1d(dims[0], dims[0], k, padding=k // 2), nn.Conv1d(dims[0], act_dim, 1))
        s_.dsed = dsed
    def forward(s_, x, gc):
        c = torch.cat([s_.temb(torch.zeros(x.shape[0], s_.dsed)), gc], -1)
        h = []
        for (r1, r2), ds in zip(s_.down, s_.ds):
            x = r2(r1(x, c), c); h.append(x); x = ds(x)
        for m in s_.mid:
            x = m(x, c)
        for (r1, r2), us in zip(s_.up, s_.us):
            x = torch.cat([x, h.pop()], 1); x = us(r2(r1(x, c), c))
        return s_.final(x)

def unet_macs(act_dim, gcond, horizon=16, dims=(256, 512, 1024)):
    u = Unet1D(act_dim, gcond, dims)
    params = sum(p.numel() for p in u.parameters())
    return macs(u, torch.zeros(1, act_dim, horizon), torch.zeros(1, gcond)), params

# Real Push-T: 2 cameras, To=2, crop 216x288, ResNet-18 (GroupNorm, no pretraining) -> 512 per image,
# agent position 2-d per step; 16 DDIM steps; action 2-d; Ta = 6 at 10 Hz. Pour/spread/mug: Ta = 8, 6-DoF actions.
r18_dp = resnet_trunk("resnet18", 216, 288)
gc_pusht = 2 * 2 * 512 + 2 * 2
u_pusht, up_pusht = unet_macs(2, gc_pusht)
gc_6dof = 2 * 2 * 512 + 2 * 7          # end-effector pose (assumed 7-d) per step; FiLM cost only
u_6dof, up_6dof = unet_macs(7, gc_6dof)
dp_pusht = 4 * r18_dp + 16 * u_pusht
dp_6dof = 4 * r18_dp + 16 * u_6dof
R["diffusion_policy"] = dict(resnet18_216x288=r18_dp, unet_pusht=u_pusht, unet_pusht_params=up_pusht,
                             unet_6dof=u_6dof, macs_per_call_pusht=dp_pusht, macs_per_call_6dof=dp_6dof,
                             calls_per_s_pusht=10 / 6, calls_per_s_ta8=10 / 8)

# ---------------------------------------------------------------- UMI (Chi et al. 2024)
# Cup arrangement: 1 wrist camera, 2 image frames, CLIP ViT-B/16 at 224, 16 DDIM steps,
# UNet down_dims [256,512,1024], action 10-d (3 pos + 6 rot + 1 gripper), Ta=6 at 10 Hz x 0.5 speed.
vitb = timm_features("vit_base_patch16_clip_224", 224, 224)
gc_umi1 = 2 * 768 + 2 * 10
u_umi1, _ = unet_macs(10, gc_umi1)
gc_umi2 = 2 * 2 * 768 + 2 * 2 * 10 + 2 * 2 * 6      # two grippers plus relative inter-gripper pose
u_umi2, _ = unet_macs(20, gc_umi2)
R["umi"] = dict(vit_b16_clip_224=vitb, unet_cup=u_umi1, unet_dish=u_umi2,
                macs_per_call_cup=2 * vitb + 16 * u_umi1, macs_per_call_dish=4 * vitb + 16 * u_umi2,
                calls_per_s=10 * 0.5 / 6)

# ---------------------------------------------------------------- ALOHA Unleashed (Zhao et al. 2024)
r50 = resnet_trunk("resnet50", 480, 640)
n_tok = 1201
d2, ff2 = 768, 3072          # width inferred: 12 layers x (4d^2 + 2 d ff) = 84.9M vs the stated 85M encoder
enc = transformer_encoder(n_tok, d2, ff2, 12) + 4 * 300 * 2048 * 512 + 1200 * 512 * d2
dec_step = detr_decoder(50, n_tok, d2, ff2, 6)            # 6 layers x 9.44M = 56.6M vs the stated 55M decoder
dec_step_cached = detr_decoder(50, n_tok, d2, ff2, 6, kv_on_memory=False)
R["aloha_unleashed"] = dict(resnet50_480x640=r50, encoder=enc, decoder_step=dec_step,
                            decoder_step_kv_cached=dec_step_cached,
                            macs_per_call=4 * r50 + enc + 50 * dec_step,
                            macs_per_call_kv_cached=4 * r50 + enc + 6 * 2 * d2 * d2 * n_tok + 50 * dec_step_cached,
                            calls_per_s=1.0)

# ---------------------------------------------------------------- RT-1 (Brohan et al. 2022)
effb3_300 = timm_features("efficientnet_b3", 300, 300)
film_tl = 1536 * 512 * 100 + 8 * 512 * 100            # 1x1 projection to 512 and TokenLearner (8 maps), small
rt1_tx = 19e6 * 48 + 8 * 2 * 48 * 48 * 1024            # 19M-parameter transformer over 48 tokens, estimated
R["rt1"] = dict(efficientnet_b3_300=effb3_300, film_tokenlearner=film_tl, transformer=rt1_tx,
                macs_per_pass=effb3_300 + film_tl + rt1_tx, passes_per_s=3)

# ---------------------------------------------------------------- SRT-H (Kim et al. 2025)
swin_t = timm_features("swin_tiny_patch4_window7_224", 224, 224)
d3, ff3 = 384, 1536                                     # HL decoder width inferred from its 16M parameters
hl_dec = detr_decoder(3, 10 * 49, d3, ff3, 6) + 10 * 49 * 768 * d3
hl = 10 * swin_t + hl_dec
effb3_224 = timm_features("efficientnet_b3", 224, 224)
ll_tx = transformer_encoder(149, 512, 3200, 4) + detr_decoder(60, 149, 512, 3200, 7) + 147 * 1536 * 512 + 60 * 512 * 20
distilbert = 6 * 8 * (4 * 768 * 768 + 2 * 768 * 3072)    # 8 instruction tokens through 6 layers
ll = 3 * effb3_224 + ll_tx + distilbert
R["srt_h"] = dict(swin_t_224=swin_t, hl_decoder=hl_dec, hl_macs_per_pass=hl, hl_passes_per_s=1 / 3,
                  efficientnet_b3_224=effb3_224, ll_transformer=ll_tx, distilbert=distilbert,
                  ll_macs_per_pass=ll, ll_passes_per_s=30 / 20,
                  macs_per_s=hl / 3 + ll * 1.5)

# ---------------------------------------------------------------- Table tennis (D'Ambrosio et al. 2023/2024)
# Table II of arXiv 2309.03315: per camera, Bayer crop 512x1024, 125 Hz, two cameras.
# Kernel weights = trainable parameters minus biases; temporal buffers add no multiplies.
layers = [(256 * 512, 128), (256 * 512, 1152), (128 * 256, 2048), (128 * 256, 18432), (128 * 256, 5120)]
det = 2 * sum(pos * w for pos, w in layers)          # two cameras
llc = 108544 // 2                                    # 2024 controller: 108,544 FLOP per call = 54,272 MACs
R["table_tennis"] = dict(detector_macs_per_frame_pair=det, detector_passes_per_s=125,
                         llc_macs_per_call=llc, llc_calls_per_s=50,
                         macs_per_s=det * 125 + llc * 50)

# ---------------------------------------------------------------- Extreme Parkour (Cheng et al. 2023), code
xp_cnn = conv_macs(54, 83, 32, 1, 5) + conv_macs(25, 39, 64, 32, 3) + lin(64 * 25 * 39, 128, 32)
xp_rnn = lin(32 + 53, 128, 32) + gru(32, 512) + lin(512, 34)
xp_depth = xp_cnn + xp_rnn
hist = 10 * lin(53, 30) + conv_macs(1, 4, 20, 30, 1, 4) + conv_macs(1, 3, 10, 20, 1, 2) + lin(30, 20)
xp_actor = lin(53 + 32 + 9 + 20, 512, 256, 128, 12) + lin(53, 128, 64, 9) + hist
R["extreme_parkour"] = dict(depth_cnn=xp_cnn, depth_rnn=xp_rnn, depth_passes_per_s=10,
                            actor=xp_actor, actor_passes_per_s=50,
                            macs_per_s=10 * xp_depth + 50 * xp_actor)

# ---------------------------------------------------------------- Robot Parkour Learning (Zhuang et al. 2023), code
rp_cnn = conv_macs(44, 60, 16, 1, 5) + conv_macs(19, 27, 32, 16, 4) + conv_macs(7, 11, 32, 32, 3) + lin(7 * 11 * 32, 128, 128)
rp_policy = gru(48 + 128, 256) + lin(256, 512, 256, 128, 12)    # proprioception taken as 48 numbers
R["robot_parkour"] = dict(depth_cnn=rp_cnn, depth_passes_per_s=10, policy=rp_policy, policy_passes_per_s=50,
                          macs_per_s=10 * rp_cnn + 50 * rp_policy)

# ---------------------------------------------------------------- Robot soccer from egocentric vision (Tirumala et al. 2024)
class ResBlk(nn.Module):
    def __init__(s_, c):
        super().__init__(); s_.a = nn.Conv2d(c, c, 3, 1, 1); s_.b = nn.Conv2d(c, c, 3, 1, 1)
    def forward(s_, x):
        return x + s_.b(torch.relu(s_.a(torch.relu(x))))
def impala_section(cin, c):
    return [nn.Conv2d(cin, c, 3, 1, 1), nn.MaxPool2d(3, 2, 1), ResBlk(c), ResBlk(c)]
soc = nn.Sequential(*impala_section(3, 8), *impala_section(8, 16), *impala_section(16, 16), nn.Flatten())
soc_conv = macs(soc, torch.zeros(1, 3, 30, 40))
flat = soc(torch.zeros(1, 3, 30, 40)).shape[-1]
soc_rest = lin(flat, 256) + lstm(256 + 60, 64) + lin(64, 256, 2 * 20)
R["robot_soccer"] = dict(conv=soc_conv, flat=flat, rest=soc_rest, macs_per_pass=soc_conv + soc_rest, passes_per_s=40)

# ---------------------------------------------------------------- ANYmal perceptive locomotion (Miki et al. 2022), Suppl. S6
height_enc = 4 * lin(52, 80, 60, 24)
belief = gru(133 + 96, 50) + gru(50, 50) + lin(50, 64, 64, 120) + lin(50, 64, 64, 96)
actor = lin(133 + 120, 256, 160, 128, 16)
R["anymal_perceptive"] = dict(macs_per_pass=height_enc + belief + actor, passes_per_s=50)

for k, v in R.items():
    print(k, {kk: (f"{vv:.4g}" if isinstance(vv, (int, float)) else vv) for kk, vv in v.items()})
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "counts.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)
