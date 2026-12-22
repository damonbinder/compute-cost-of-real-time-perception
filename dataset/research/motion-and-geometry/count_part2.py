"""Second batch of counts: detectors behind MOT trackers (YOLOX from the official repo's model definitions,
Faster R-CNN R101-FPN from torchvision), DPT and Depth Anything V2 (transformers model classes built from the
public config.json files, random weights), and SAM 2's Hiera-B+ image encoder trunk (timm). No pretrained weights.
FLOP = 2 x MAC. Run: python -I count_part2.py (downloads model configurations from Hugging Face; set HF_HOME to choose where)"""
import sys, os, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("HF_HOME", os.path.join(HERE, "sources", "hf_home"))
import torch, torch.nn as nn
from counter import count
torch.set_grad_enabled(False)
out = {}
def rec(key, r, note=""):
    r = {k: v for k, v in r.items() if k in ("macs", "flop", "params")}; r["note"] = note; out[key] = r
    print(f"{key:34s} GMAC {r['macs']/1e9:9.2f}  GFLOP {r['flop']/1e9:9.2f}  params(M) {r['params']/1e6:7.2f}  {note}", flush=True)
which = sys.argv[1:] or ["yolox", "tracktor", "dpt", "da", "sam2"]

if "yolox" in which:
    sys.path.insert(0, os.path.join(HERE, "sources", "yolox_repo"))
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
    for name, depth, width, dw, hw in [("yolox_s_640", 0.33, 0.50, False, (640, 640)),
                                       ("yolox_x_800x1440", 1.33, 1.25, False, (800, 1440)),
                                       ("yolox_m_608x1088", 0.67, 0.75, False, (608, 1088)),
                                       ("yolox_s_608x1088", 0.33, 0.50, False, (608, 1088)),
                                       ("yolox_nano_608x1088", 0.33, 0.25, True, (608, 1088))]:
        inch = [256, 512, 1024]
        m = YOLOX(YOLOPAFPN(depth, width, in_channels=inch, depthwise=dw), YOLOXHead(1, width, in_channels=inch, depthwise=dw))
        m.head.decode_in_inference = False
        rec(name, count(m, torch.zeros(1, 3, *hw)), "1 class (person) head, as in ByteTrack")
    sys.path.pop(0)

if "tracktor" in which:
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    bb = resnet_fpn_backbone(backbone_name="resnet101", weights=None, trainable_layers=0)
    m = FasterRCNN(bb, num_classes=2, min_size=800, max_size=1422, rpn_post_nms_top_n_test=1000, box_detections_per_img=100)
    m.eval()
    # count backbone+FPN+RPN head on the resized frame, and the box head on 1000 proposals separately (RoIAlign not counted)
    rec("frcnn_r101fpn_backbone_rpn_800x1422",
        count(m, torch.zeros(1, 3, 800, 1408), fn=lambda mm, x: (lambda f: (f, mm.rpn.head(list(f.values()))))(mm.backbone(x))),
        "ResNet-101-FPN + RPN head on 800x1408 (1422 padded to a multiple of 32 would be 1440; 1408 used, within 2%)")
    rec("frcnn_box_head_1000rois", count(m.roi_heads.box_head, torch.zeros(1000, 256, 7, 7)),
        "TwoMLPHead on 1000 RoIs (predictor 1024->2 classes negligible)")

if "dpt" in which or "da" in which:
    from transformers import DPTConfig, DPTForDepthEstimation, DepthAnythingConfig, DepthAnythingForDepthEstimation
    cfgdir = os.path.join(HERE, "sources", "hf_configs")
    def load(cls, f): return cls.from_dict(json.load(open(os.path.join(cfgdir, f))))
if "dpt" in which:
    cfg = load(DPTConfig, "Intel_dpt-hybrid-midas.json"); 
    m = DPTForDepthEstimation(cfg).eval()
    rec("dpt_hybrid_384x384", count(m, torch.zeros(1, 3, 384, 384), fn=lambda mm, x: mm(pixel_values=x).predicted_depth),
        "ViT-Hybrid (ResNet-50 stem + ViT-B) DPT at 384x384 (HF class fixes the hybrid input size)")
if "da" in which:
    for size in ["Small", "Large"]:
        cfg = load(DepthAnythingConfig, f"depth-anything_Depth-Anything-V2-{size}-hf.json")
        m = DepthAnythingForDepthEstimation(cfg).eval()
        for tag, hw in [("kitti_518x1708", (518, 1708)), ("nyu_518x686", (518, 686))]:
            rec(f"depth_anything_v2_{size.lower()}_{tag}", count(m, torch.zeros(1, 3, *hw), fn=lambda mm, x: mm(pixel_values=x).predicted_depth),
                "shorter side resized to 518, longer side to a multiple of 14")

if "sam2" in which:
    import timm
    m = timm.create_model("sam2_hiera_base_plus", pretrained=False, features_only=True).eval()
    rec("sam2_hiera_bplus_trunk_1024", count(m, torch.zeros(1, 3, 1024, 1024)), "Hiera-B+ trunk only (no FPN neck, memory attention, decoder)")

fn = os.path.join(HERE, "counts_part2.json")
old = json.load(open(fn)) if os.path.exists(fn) else {}
old.update(out); json.dump(old, open(fn, "w"), indent=1)
