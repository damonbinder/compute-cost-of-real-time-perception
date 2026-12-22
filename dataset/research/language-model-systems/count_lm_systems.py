"""Compute counts for the language-model-backbone rows in language-model-systems.md.

Created 2026-12-15. Convention: FLOP = 2 x multiply-accumulates (MACs). Counted:
linear layers, convolutions (patch embeddings), and the two attention products (q.k and attn.v).
Not counted: normalisation, activations, rotary embeddings, softmax, pooling, element-wise ops.

Vision encoders (timm ViTs) are built without weights and counted with fvcore at the deployed input
shape, with timm's fused attention switched off so the attention products are seen. Language-model
and action-expert transformers are counted with an explicit per-layer formula from the published
configs (cited in the note); check_decoder_formula() compares that formula with fvcore on a
2-layer Llama built from transformers. Run with the still-image-networks venv:
    ../../still-image-networks/.venv/bin/python count_lm_systems.py
Writes counts.json beside this file.
"""
import json, os
os.environ.setdefault("TIMM_FUSED_ATTN", "0")
import torch, timm
from fvcore.nn import FlopCountAnalysis

torch.set_grad_enabled(False)
KEEP = ("conv", "linear", "addmm", "matmul", "bmm", "einsum", "mm", "baddbmm")
HERE = os.path.dirname(os.path.abspath(__file__))


def macs(model, *inputs):
    model.eval()
    fa = FlopCountAnalysis(model, inputs)
    fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
    return sum(v for k, v in fa.by_operator().items() if any(s in k for s in KEEP))


class Feats(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.forward_features(x)


def vit_macs(name, size, **kw):
    m = timm.create_model(name, pretrained=False, num_classes=0, img_size=size, **kw)
    return macs(Feats(m), torch.zeros(1, 3, size, size))


# ---------------------------------------------------------------- transformer formula
def layer_linear_macs(d, heads, kv, hd, ff, gated=True):
    """Per-token MACs of one decoder layer's linear maps (q, k, v, o, MLP)."""
    return d * heads * hd + 2 * d * kv * hd + heads * hd * d + (3 if gated else 2) * d * ff


def stack_macs(n_tok, ctx_sum, layers, d, heads, kv, hd, ff, gated=True):
    """n_tok tokens through `layers` layers; ctx_sum = sum over those tokens of positions attended."""
    lin = n_tok * layer_linear_macs(d, heads, kv, hd, ff, gated)
    att = 2 * heads * hd * ctx_sum          # q.k and attn.v
    return layers * (lin + att)


def causal_ctx(n, start=0):
    """Sum of attended positions for tokens start+1..start+n under a causal mask."""
    return sum(start + i for i in range(1, n + 1))


def check_decoder_formula():
    from transformers import LlamaConfig, LlamaModel
    cfg = LlamaConfig(hidden_size=512, intermediate_size=1376, num_hidden_layers=2, num_attention_heads=8,
                      num_key_value_heads=2, vocab_size=100, attn_implementation="eager")
    m = LlamaModel(cfg)
    n = 64
    fv = macs(m, torch.zeros(1, n, dtype=torch.long))
    fm = stack_macs(n, n * n, 2, 512, 8, 2, 64, 1376)   # eager attention computes the full n x n product
    return fv, fm


# ---------------------------------------------------------------- configs (sources in the note)
GEMMA_2B = dict(d=2048, layers=18, heads=8, kv=1, hd=256, ff=16384)      # openpi gemma.py "gemma_2b"
GEMMA_300M = dict(d=1024, layers=18, heads=8, kv=1, hd=256, ff=4096)     # openpi gemma.py "gemma_300m"
LLAMA2_7B = dict(d=4096, layers=32, heads=32, kv=32, hd=128, ff=11008)   # transformers LlamaConfig defaults
LLAMA2_VOCAB = 32064                                                     # openvla-7b config.json
SMOLLM_360M = dict(d=960, layers=32, heads=15, kv=5, hd=64, ff=2560)     # SmolVLM2-500M text_config
QWEN2_7B = dict(d=3584, layers=28, heads=28, kv=4, hd=128, ff=18944)     # LLaVA-Video-7B-Qwen2 config.json
QWEN2_72B = dict(d=8192, layers=80, heads=64, kv=8, hd=128, ff=29568)    # LLaVA-Video-72B-Qwen2 config.json


def S(cfg, n_tok, ctx_sum, layers=None):
    c = dict(cfg); L = layers if layers is not None else c.pop("layers")
    c.pop("layers", None)
    return stack_macs(n_tok, ctx_sum, L, **c)


out = {}
fv, fm = check_decoder_formula()
out["formula_check"] = {"fvcore_2layer_llama_macs": fv, "formula_macs": fm, "ratio": fv / fm}
print("decoder formula check: fvcore %.4e formula %.4e ratio %.4f" % (fv, fm, fv / fm))

# ---------------------------------------------------------------- vision encoders
V = {}
V["siglip_so400m_224"] = vit_macs("vit_so400m_patch14_siglip_224", 224)          # PaliGemma / Prismatic SigLIP
V["dinov2_L14_reg4_224"] = vit_macs("vit_large_patch14_reg4_dinov2", 224)        # Prismatic DINOv2
V["siglip_so400m_384_26layers"] = vit_macs("vit_so400m_patch14_siglip_384", 384, depth=26)  # LLaVA-Video (last layer deleted)
V["siglip_B16_512"] = vit_macs("vit_base_patch16_siglip_512", 512)               # SmolVLM2 vision tower
out["vision_macs_per_image"] = V
for k, v in V.items():
    print("%-28s %.4e MAC per image" % (k, v))

rows = {}

# ---------------------------------------------------------------- pi0 (openpi)
def pi0_call(n_cam_slots, H, text=48, steps=10):
    img_tok = 256 * n_cam_slots
    P = img_tok + text
    vision = n_cam_slots * V["siglip_so400m_224"] + img_tok * 1152 * 2048          # SigLIP + projector
    prefix = S(GEMMA_2B, P, P * P)                                                     # bidirectional prefix
    Sx = 1 + H                                                                         # state token + H action tokens
    suffix_step = S(GEMMA_300M, Sx, Sx * (P + Sx))
    small_step = H * (32 * 1024 + 2048 * 1024 + 1024 * 1024 + 1024 * 32) + 32 * 1024  # action/time MLPs, state proj
    total = vision + prefix + steps * (suffix_step + small_step)
    return dict(vision=vision, prefix_llm=prefix, expert_per_step=suffix_step + small_step,
                steps=steps, prefix_tokens=P, total=total)

rows["pi0_H50"] = pi0_call(3, 50)          # pi0 paper robots: H = 50
rows["pi0_ALOHA_H25"] = pi0_call(3, 25)    # OpenVLA-OFT paper Table IX: chunk 25

# ---------------------------------------------------------------- OpenVLA (Prismatic-7B), BridgeData WidowX
def prismatic_image():
    enc = V["dinov2_L14_reg4_224"] + V["siglip_so400m_224"]
    proj = 256 * (2176 * 8704 + 8704 * 4096 + 4096 * 4096)                              # fused-gelu-mlp
    return enc, proj

enc, proj = prismatic_image()
text = 20                                   # 19 tokens incl. BOS for "In: What action ... put carrot on plate?\nOut:" + empty token 29871
n = 256 + text
pre = S(LLAMA2_7B, n, causal_ctx(n))
dec = sum(S(LLAMA2_7B, 1, n + i) for i in range(1, 7))   # 6 more action tokens
head = 7 * 4096 * LLAMA2_VOCAB
rows["openvla_bridge"] = dict(vision=enc, projector=proj, prefill=pre, decode=dec, lm_head=head,
                             tokens=n, total=enc + proj + pre + dec + head)

# ---------------------------------------------------------------- OpenVLA-OFT+ on ALOHA
def oft_call(prompt_tok):
    enc, proj = prismatic_image()
    vis = 3 * (enc + proj)
    film = 3 * 2 * 4096 * (1024 * 24 + 1152 * 27)            # scale+shift Linear(4096->vision dim) per block, per image
    proprio = 14 * 4096 + 4096 * 4096
    act = 25 * 14
    n = prompt_tok + 3 * 256 + 1 + act + 1                   # prompt incl. BOS, patches, proprio, action placeholders, stop
    ctx = causal_ctx(n) + act * (act - 1) // 2               # action block attends bidirectionally within itself
    llm = S(LLAMA2_7B, n, ctx)
    head = 25 * (57344 * 4096 + 2 * 4096 * 4096 + 4096 * 14) # L1 regression MLPResNet
    total = vis + film + proprio + llm + head
    return dict(vision_and_projector=vis, film=film, llm=llm, action_head=head, tokens=n, total=total)

rows["oft_fold_shirt"] = oft_call(18)
rows["oft_scoop"] = oft_call(22)
rows["oft_pot"] = oft_call(20)

# ---------------------------------------------------------------- SmolVLA on SO-100
def smolvla_call(text_tok, n_img=2, H=50, steps=10):
    vis = n_img * V["siglip_B16_512"] + n_img * 64 * (768 * 16) * 960      # encoder + pixel-shuffle connector
    P = n_img * 64 + text_tok + 1
    vlm = S(SMOLLM_360M, P, P * P, layers=16)                              # first 16 of 32 layers
    d_e, ff_e = 720, 2048                                                  # width 0.75 x 960; get_intermediate_size(720)
    sa = H * (d_e * 960 + 2 * d_e * 320 + 960 * d_e + 3 * d_e * ff_e) + 2 * 15 * 64 * H * (P + H)
    ca = H * (d_e * 960 + 960 * d_e + 3 * d_e * ff_e) + 2 * P * 320 * 320 + 2 * 15 * 64 * H * P
    step = 8 * sa + 8 * ca + H * (6 * 720 + 1440 * 720 + 720 * 720 + 720 * 6)
    state = 6 * 960
    total = vis + vlm + steps * step + state
    return dict(vision=vis, vlm=vlm, expert_per_step=step, prefix_tokens=P, total=total)

rows["smolvla_so100"] = smolvla_call(13)

# ---------------------------------------------------------------- LLaVA-Video (64 frames)
def llava_video(cfg, text_tok=150):
    d = cfg["d"]
    per_frame_vis = V["siglip_so400m_384_26layers"] + 729 * (1152 * d + d * d)     # SigLIP + mlp2x_gelu projector
    vis = 64 * per_frame_vis
    n = 64 * (196 + 14) + text_tok                                                   # bilinear 27->14, grid newline per row
    pre = S(cfg, n, causal_ctx(n))
    dec = S(cfg, 1, n + 1)
    head = 2 * d * 152064
    return dict(vision_and_projector=vis, prefill=pre, decode=dec, lm_head=head, tokens=n,
                total=vis + pre + dec + head)

rows["llava_video_7b"] = llava_video(QWEN2_7B)
rows["llava_video_72b"] = llava_video(QWEN2_72B)

out["per_call_macs"] = rows
for k, r in rows.items():
    print("%-20s total %.4e MAC per call  (%s)" % (k, r["total"], ", ".join("%s %.3g" % (a, b) for a, b in r.items() if a != "total")))
json.dump(out, open(os.path.join(HERE, "counts.json"), "w"), indent=1)
