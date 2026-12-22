"""Compute counts for the picking rows in picking.md.

Convention: FLOP = 2 x multiply-accumulates (MACs). Only convolutions (incl. transposed),
linear layers, matrix products and attention products are counted. Normalisation, activations,
pooling and element-wise operations are not counted.

Networks are built without weights and counted with fvcore at the deployed input shape, or by hand
from published layer tables where noted. Run with the still-image-networks venv:
    ../../still-image-networks/.venv/bin/python count_picking.py
Writes counts.json beside this file.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache")
os.makedirs(CACHE, exist_ok=True)
for k in ("HF_HOME", "TORCH_HOME", "YOLO_CONFIG_DIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TRANSFORMERS_CACHE"):
    os.environ[k] = CACHE
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from fvcore.nn import FlopCountAnalysis

torch.set_grad_enabled(False)
KEEP = ("conv", "linear", "addmm", "matmul", "bmm", "einsum", "mm", "baddbmm")


def macs(model, *inputs):
    model.eval()
    fa = FlopCountAnalysis(model, inputs)
    fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
    return sum(v for k, v in fa.by_operator().items() if any(s in k for s in KEEP))


def conv_macs(h_out, w_out, c_out, c_in, k_h, k_w=None):
    k_w = k_h if k_w is None else k_w
    return h_out * w_out * c_out * c_in * k_h * k_w


R = {}

# ---------------------------------------------------------------- GG-CNN (Morrison et al. 2018)
# Architecture from github.com/dougsm/ggcnn models/ggcnn.py (same as the RSS paper's Keras model).
class GGCNN(nn.Module):
    def __init__(self):
        super().__init__()
        f = [32, 16, 8, 8, 16, 32]; k = [9, 5, 3, 3, 5, 9]; s = [3, 2, 2, 2, 2, 3]
        self.c1 = nn.Conv2d(1, f[0], k[0], stride=s[0], padding=3)
        self.c2 = nn.Conv2d(f[0], f[1], k[1], stride=s[1], padding=2)
        self.c3 = nn.Conv2d(f[1], f[2], k[2], stride=s[2], padding=1)
        self.t1 = nn.ConvTranspose2d(f[2], f[3], k[3], stride=s[3], padding=1, output_padding=1)
        self.t2 = nn.ConvTranspose2d(f[3], f[4], k[4], stride=s[4], padding=2, output_padding=1)
        self.t3 = nn.ConvTranspose2d(f[4], f[5], k[5], stride=s[5], padding=3, output_padding=1)
        self.heads = nn.ModuleList([nn.Conv2d(f[5], 1, 2) for _ in range(4)])

    def forward(self, x):
        for m in (self.c1, self.c2, self.c3, self.t1, self.t2, self.t3):
            x = F.relu(m(x))
        return [h(x) for h in self.heads]

g = GGCNN()
R["ggcnn"] = {"mac": macs(g, torch.zeros(1, 1, 300, 300)),
              "params": sum(p.numel() for p in g.parameters())}

# ---------------------------------------------------------------- FC-GQ-CNN (Satish et al. 2019)
# gqcnn cfg/train_dex-net_4.0_fc_pj.yaml: conv1_1 9x9x16, conv1_2 5x5x16 + pool2, conv2_1 5x5x16,
# conv2_2 5x5x16 + pool2, all VALID; fc3 128, fc4 128, fc5 32 (16 angular bins x 2). For a 96x96
# crop the map before fc3 is 17x17x16, so fc3 becomes a 17x17 conv; fc4, fc5 become 1x1 convs.
# Input depth is subtracted per depth bin (im_depth_sub), so the policy runs a batch of 16 images
# (num_depth_bins 16, cfg/examples/replication/dex-net_4.0_fc_pj.yaml). Paper Table III: 386x516.
class FCGQCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c11 = nn.Conv2d(1, 16, 9); self.c12 = nn.Conv2d(16, 16, 5)
        self.c21 = nn.Conv2d(16, 16, 5); self.c22 = nn.Conv2d(16, 16, 5)
        self.fc3 = nn.Conv2d(16, 128, 17); self.fc4 = nn.Conv2d(128, 128, 1); self.fc5 = nn.Conv2d(128, 32, 1)

    def forward(self, x):
        x = F.relu(self.c11(x)); x = F.max_pool2d(F.relu(self.c12(x)), 2)
        x = F.relu(self.c21(x)); x = F.max_pool2d(F.relu(self.c22(x)), 2)
        return self.fc5(F.relu(self.fc4(F.relu(self.fc3(x)))))

fc = FCGQCNN()
one = macs(fc, torch.zeros(1, 1, 386, 516))
out = fc(torch.zeros(1, 1, 386, 516)).shape
R["fcgqcnn"] = {"mac_per_depth_bin": one, "depth_bins": 16, "mac": 16 * one,
                "output_map": list(out), "grasps_evaluated": out[2] * out[3] * 16 * 16,
                "params": sum(p.numel() for p in fc.parameters())}

# ---------------------------------------------------------------- Dex-Net 4.0 GQ-CNN (Mahler et al. 2019)
# Materials and Methods: conv1_1 16 9x9 (1x pool), conv1_2 16 5x5 (2x), conv2_1 16 5x5 (1x),
# conv2_2 16 5x5 (2x), fc3 128, pc1 16, fc4 128; 96x96 thumbnails; output 2. VALID padding as in
# the gqcnn configs. Same sizes taken for the suction and parallel-jaw networks (paper text).
class GQCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c11 = nn.Conv2d(1, 16, 9); self.c12 = nn.Conv2d(16, 16, 5)
        self.c21 = nn.Conv2d(16, 16, 5); self.c22 = nn.Conv2d(16, 16, 5)
        self.fc3 = nn.Linear(17 * 17 * 16, 128); self.pc1 = nn.Linear(1, 16)
        self.fc4 = nn.Linear(128 + 16, 128); self.fc5 = nn.Linear(128, 2)

    def forward(self, x, z):
        x = F.relu(self.c11(x)); x = F.max_pool2d(F.relu(self.c12(x)), 2)
        x = F.relu(self.c21(x)); x = F.max_pool2d(F.relu(self.c22(x)), 2)
        x = F.relu(self.fc3(x.flatten(1)))
        return self.fc5(F.relu(self.fc4(torch.cat([x, F.relu(self.pc1(z))], 1))))

gq = GQCNN()
per_eval = macs(gq, torch.zeros(1, 1, 96, 96), torch.zeros(1, 1))
# CEM in gqcnn/grasping/policy/policy.py: evaluates the seed set, then num_gmm_samples in each of the
# remaining iterations and the final set: seed + num_iters * gmm. PJ 128 + 3*64; suction 200 + 3*50
# (cfg/examples/replication/dex-net_4.0_pj.yaml, _suction.yaml).
n_eval = (128 + 3 * 64) + (200 + 3 * 50)
R["dexnet4"] = {"mac_per_eval": per_eval, "evals_per_grasp": n_eval, "mac": per_eval * n_eval,
                "params": sum(p.numel() for p in gq.parameters())}

# ---------------------------------------------------------------- Mask R-CNN R101-FPN (DeepApple / MSU 2022)
# 1280x720 RealSense frame, torchvision default transform resizes to 750x1333 (min 800, max 1333).
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
bb = resnet_fpn_backbone(backbone_name="resnet101", weights=None, trainable_layers=5)

class BackboneRPN(nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb
        self.conv = nn.Conv2d(256, 256, 3, padding=1)
        self.cls = nn.Conv2d(256, 3, 1); self.box = nn.Conv2d(256, 12, 1)

    def forward(self, x):
        feats = self.bb(x)
        out = []
        for f in feats.values():
            t = F.relu(self.conv(f)); out += [self.cls(t), self.box(t)]
        return out

H, W = 750, 1333
H32, W32 = 768, 1344           # torchvision pads to a multiple of 32
m_bb = macs(BackboneRPN(bb), torch.zeros(1, 3, H32, W32))
# ROI heads (torchvision defaults): 1000 test proposals through TwoMLPHead (256*7*7 -> 1024 -> 1024)
# and predictors (1024 -> 2 classes, 1024 -> 8); mask head on up to 100 detections:
# four 3x3 convs 256->256 on 14x14, a 2x2 stride-2 transposed conv 256->256 to 28x28, 1x1 conv to classes.
box_head = 1000 * (256 * 7 * 7 * 1024 + 1024 * 1024 + 1024 * 2 + 1024 * 8)
def mask_head(n):
    return n * (4 * conv_macs(14, 14, 256, 256, 3) + 14 * 14 * 256 * 256 * 4 + 28 * 28 * 2 * 256)
R["maskrcnn_r101"] = {"input": [H, W], "mac_backbone_fpn_rpn": m_bb, "mac_box_head": box_head,
                      "mac_mask_head_per_det": mask_head(1),
                      "note": "mask head counted for 10 detections in the row"}

# ---------------------------------------------------------------- Grounding DINO (Swin-T) + EfficientViT-SAM-L2 (MSU 2026)
try:
    from transformers import GroundingDinoConfig, GroundingDinoForObjectDetection, SamConfig
    from transformers.models.sam.modeling_sam import SamMaskDecoder, SamPositionalEmbedding, SamPromptEncoder
    cfg = GroundingDinoConfig()            # defaults: Swin-T backbone, 900 queries, 6+6 layers, BERT-base text
    gd = GroundingDinoForObjectDetection(cfg).eval()

    class GDWrap(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, px, ids, am):
            o = self.m(pixel_values=px, input_ids=ids, attention_mask=am)
            return o.logits, o.pred_boxes

    ids = torch.tensor([[101, 6207, 1012, 102]])   # "[CLS] apple . [SEP]" (BERT uncased ids)
    am = torch.ones_like(ids)
    gd_mac = macs(GDWrap(gd), torch.zeros(1, 3, 750, 1333), ids, am)
    R["grounding_dino_t"] = {"input": [750, 1333], "mac": gd_mac,
                             "params": sum(p.numel() for p in gd.parameters()),
                             "backbone": cfg.backbone_config.model_type if cfg.backbone_config else None}
    # SAM mask decoder (shared by EfficientViT-SAM): image embedding 256x64x64, one box prompt.
    sc = SamConfig()
    dec = SamMaskDecoder(sc.mask_decoder_config).eval()
    pe = SamPositionalEmbedding(sc.vision_config).eval()

    class DecWrap(nn.Module):
        def __init__(self, dec):
            super().__init__(); self.dec = dec
        def forward(self, emb, pos, sparse, dense):
            return self.dec(image_embeddings=emb, image_positional_embeddings=pos,
                            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                            multimask_output=False)[0]

    emb = torch.zeros(1, 256, 64, 64); pos = torch.zeros(1, 256, 64, 64)
    sparse = torch.zeros(1, 1, 2, 256); dense = torch.zeros(1, 256, 64, 64)
    R["sam_mask_decoder"] = {"mac_per_box": macs(DecWrap(dec), emb, pos, sparse, dense)}
except Exception as e:  # record the failure rather than fall back silently
    R["grounding_dino_t"] = {"error": repr(e)}

# ---------------------------------------------------------------- FCN-8s and FCN-AlexNet at 500x500 (kiwifruit)
# Caffe FCN definitions (Long et al. 2015): conv1_1 pad 100; fc6 7x7 (VGG) / 6x6 (AlexNet) conv,
# fc7 1x1, score 1x1, then deconvolutions. 4 classes (calyx, cane, wire, background).
def vgg_fcn8s_macs(h, w, ncls=4):
    m = 0
    cfg = [(3, 64), (64, 64), 'P', (64, 128), (128, 128), 'P', (128, 256), (256, 256), (256, 256), 'P',
           (256, 512), (512, 512), (512, 512), 'P', (512, 512), (512, 512), (512, 512), 'P']
    hh, ww = h + 198, w + 198       # pad 100 on conv1_1: 3x3 conv out = in + 200 - 2
    first = True
    pool_sizes = []
    for c in cfg:
        if c == 'P':
            hh, ww = -(-hh // 2), -(-ww // 2); pool_sizes.append((hh, ww)); continue
        m += conv_macs(hh, ww, c[1], c[0], 3)
        if not first:
            pass
        first = False
        if c == (3, 64):
            pass
        # subsequent 3x3 convs pad 1 keep size
    hh6, ww6 = hh - 6, ww - 6
    m += conv_macs(hh6, ww6, 4096, 512, 7) + conv_macs(hh6, ww6, 4096, 4096, 1) + conv_macs(hh6, ww6, ncls, 4096, 1)
    p4, p3 = pool_sizes[3], pool_sizes[2]
    m += conv_macs(p4[0], p4[1], ncls, 512, 1) + conv_macs(p3[0], p3[1], ncls, 256, 1)   # score_pool4, score_pool3
    # deconvolutions (upscore2 4x4 s2, upscore_pool4 4x4 s2, upscore8 16x16 s8), ncls->ncls
    m += (2 * hh6 + 2) ** 2 // 1 * 0  # placeholder kept zero; transposed convs counted below
    up2 = (2 * hh6 + 2) * (2 * ww6 + 2) * ncls * ncls * 4 * 4 // 4
    up4 = (2 * p4[0] + 2) * (2 * p4[1] + 2) * ncls * ncls * 4 * 4 // 4
    up8 = (8 * p3[0] + 8) * (8 * p3[1] + 8) * ncls * ncls * 16 * 16 // 64
    return m + up2 + up4 + up8

def alexnet_fcn_macs(h, w, ncls=4):
    hh, ww = (h + 200 - 11) // 4 + 1, (w + 200 - 11) // 4 + 1
    m = conv_macs(hh, ww, 96, 3, 11)
    hh, ww = (hh - 3) // 2 + 1 + ((hh - 3) % 2 > 0), (ww - 3) // 2 + 1 + ((ww - 3) % 2 > 0)
    m += conv_macs(hh, ww, 256, 48, 5)                       # group 2
    hh, ww = (hh - 3) // 2 + 1 + ((hh - 3) % 2 > 0), (ww - 3) // 2 + 1 + ((ww - 3) % 2 > 0)
    m += conv_macs(hh, ww, 384, 256, 3) + conv_macs(hh, ww, 384, 192, 3) + conv_macs(hh, ww, 256, 192, 3)
    hh, ww = (hh - 3) // 2 + 1 + ((hh - 3) % 2 > 0), (ww - 3) // 2 + 1 + ((ww - 3) % 2 > 0)
    hh, ww = hh - 5, ww - 5
    m += conv_macs(hh, ww, 4096, 256, 6) + conv_macs(hh, ww, 4096, 4096, 1) + conv_macs(hh, ww, ncls, 4096, 1)
    m += (32 * hh + 32) * (32 * ww + 32) * ncls * ncls * 64 * 64 // (32 * 32)   # upscore 64x64 s32
    return m

R["fcn8s_500"] = {"mac": vgg_fcn8s_macs(500, 500)}
R["fcn_alexnet_500"] = {"mac": alexnet_fcn_macs(500, 500)}

# ---------------------------------------------------------------- YOLOv3-320 and Darknet-19 at 224 (Vegebot)
def cbl(ci, co, k, s=1):
    return nn.Conv2d(ci, co, k, s, k // 2, bias=False)

class Res(nn.Module):
    def __init__(self, c):
        super().__init__(); self.a = cbl(c, c // 2, 1); self.b = cbl(c // 2, c, 3)
    def forward(self, x):
        return x + self.b(F.leaky_relu(self.a(x), 0.1))

class YOLOv3(nn.Module):
    """Darknet-53 + YOLOv3 head (yolov3.cfg), 3 anchors x (5 + nc) outputs per scale."""
    def __init__(self, nc=80):
        super().__init__()
        def stage(ci, co, n):
            return nn.Sequential(cbl(ci, co, 3, 2), *[Res(co) for _ in range(n)])
        self.stem = cbl(3, 32, 3)
        self.s1 = stage(32, 64, 1); self.s2 = stage(64, 128, 2); self.s3 = stage(128, 256, 8)
        self.s4 = stage(256, 512, 8); self.s5 = stage(512, 1024, 4)
        no = 3 * (5 + nc)
        def block(ci, c):
            return nn.Sequential(cbl(ci, c, 1), cbl(c, 2 * c, 3), cbl(2 * c, c, 1), cbl(c, 2 * c, 3), cbl(2 * c, c, 1))
        self.b5 = block(1024, 512); self.o5 = nn.Sequential(cbl(512, 1024, 3), nn.Conv2d(1024, no, 1))
        self.r5 = cbl(512, 256, 1)
        self.b4 = block(768, 256); self.o4 = nn.Sequential(cbl(256, 512, 3), nn.Conv2d(512, no, 1))
        self.r4 = cbl(256, 128, 1)
        self.b3 = block(384, 128); self.o3 = nn.Sequential(cbl(128, 256, 3), nn.Conv2d(256, no, 1))
    def forward(self, x):
        x = self.s2(self.s1(self.stem(x))); c3 = self.s3(x); c4 = self.s4(c3); c5 = self.s5(c4)
        p5 = self.b5(c5); y5 = self.o5(p5)
        p4 = self.b4(torch.cat([F.interpolate(self.r5(p5), scale_factor=2), c4], 1)); y4 = self.o4(p4)
        p3 = self.b3(torch.cat([F.interpolate(self.r4(p4), scale_factor=2), c3], 1)); y3 = self.o3(p3)
        return y5, y4, y3

y3_320_coco = macs(YOLOv3(80), torch.zeros(1, 3, 320, 320))
y3_320_1 = macs(YOLOv3(1), torch.zeros(1, 3, 320, 320))

class Darknet19(nn.Module):
    def __init__(self, nc=4):
        super().__init__()
        L = []
        ci = 3
        spec = [32, 'M', 64, 'M', 128, (64, 1), 128, 'M', 256, (128, 1), 256, 'M',
                512, (256, 1), 512, (256, 1), 512, 'M', 1024, (512, 1), 1024, (512, 1), 1024]
        for s in spec:
            if s == 'M':
                L.append(nn.MaxPool2d(2)); continue
            co, k = (s, 3) if isinstance(s, int) else s
            L += [cbl(ci, co, k), nn.LeakyReLU(0.1)]; ci = co
        L.append(nn.Conv2d(ci, nc, 1))
        self.f = nn.Sequential(*L)
    def forward(self, x):
        return self.f(x).mean((2, 3))

d19 = macs(Darknet19(4), torch.zeros(1, 3, 224, 224))
R["yolov3_320"] = {"mac_coco_head": y3_320_coco, "mac_1class": y3_320_1}
R["darknet19_224"] = {"mac": d19}

# ---------------------------------------------------------------- RefineNet-101 at 480x640 (ACRV Cartman)
# ResNet-101 trunk (torchvision) + 4-cascade RefineNet decoder (Lin et al. 2017): each RefineNet
# block has 2 RCUs (two 3x3 convs) per input path, multi-resolution fusion (3x3 conv per input),
# chained residual pooling (4 stages, a 3x3 conv each) and an output RCU. Widths: 512 for
# RefineNet-4, 256 for the rest; 1/4-resolution output, 3x3 classifier to 57 classes.
def resnet_trunk(name, h, w):
    m = getattr(torchvision.models, name)(weights=None)
    trunk = nn.Sequential(*list(m.children())[:-2])
    return macs(trunk, torch.zeros(1, 3, h, w))

def refinenet_decoder(h, w, ncls=57):
    feats = [(h // 32, w // 32, 2048, 512), (h // 16, w // 16, 1024, 256), (h // 8, w // 8, 512, 256), (h // 4, w // 4, 256, 256)]
    m = 0; prev = None
    for (fh, fw, cin, c) in feats:
        m += conv_macs(fh, fw, c, cin, 3)                     # adapt conv
        m += 2 * 2 * conv_macs(fh, fw, c, c, 3)               # 2 RCUs on this path
        if prev is not None:
            ph, pw, pc = prev
            m += 2 * 2 * conv_macs(ph, pw, pc, pc, 3)         # 2 RCUs on the incoming coarser path
            m += conv_macs(ph, pw, c, pc, 3) + conv_macs(fh, fw, c, c, 3)   # MRF convs
        m += 4 * conv_macs(fh, fw, c, c, 3)                   # CRP
        m += 2 * conv_macs(fh, fw, c, c, 3)                   # output RCU
        prev = (fh, fw, c)
    m += conv_macs(h // 4, w // 4, ncls, 256, 3)
    return m

R["refinenet101_480x640"] = {"mac_trunk": resnet_trunk("resnet101", 480, 640),
                             "mac_decoder": refinenet_decoder(480, 640)}

json.dump(R, open(os.path.join(HERE, "counts.json"), "w"), indent=1, default=str)
for k, v in R.items():
    print(k, v)
