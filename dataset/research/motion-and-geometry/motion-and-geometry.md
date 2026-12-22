# Motion and geometry

This note derives 41 rows: single-object tracking (14, three of them on the VideoCube set with a human baseline), optical flow (8), monocular depth (10), stereo (3), video object segmentation (2), and phone hand and body tracking (4). Seven rows have a measured comparison with people: three head to head (VideoCube tracking) and four against annotator agreement on the same images and measure (MediaPipe Hands, BlazePose). Every system in those seven is below the human level.

Conventions. FLOP = 2 x multiply-accumulates (MAC), counting convolutions, linear layers, and matrix products, including attention and correlation volumes. One pass is one video frame (or one frame pair for flow, one stereo pair for stereo). The clock is the benchmark video's frame rate, as given under each task. For trackers the fixed template is embedded once and excluded, except in one-stream transformers (OSTrack, MixFormer), which re-embed it every frame; there it counts in `input_numbers_per_pass` but not in new input. Several published tracker figures are labelled "FLOPs" but are MACs. LightTrack quotes SiamFC at "2.7G Flops", and one SiamFC search pass counts at 2.72 GMAC. So LightTrack's and the MixFormer group's figures are read as MACs and doubled.

## Scripts and what they count

- `counter.py`: fvcore wrapper that adds handles for attention.
- `count_part1.py`: SiamFC, GOTURN, OSTrack-256 backbone check, MixFormerV2-S estimate, MEgATrack DetNet-F/KeyNet-F, FlowNetS, RAFT and RAFT-small (torchvision), Monodepth2, FastDepth. These are built from the papers' layer tables, or from the reference repositories' layer configs read as text (FlowNetS: NVIDIA flownet2-pytorch; Monodepth2 decoder; FastDepth). Output `counts_part1.json`.
- `count_part2.py`: DPT-Hybrid and Depth Anything V2 Small/Large (transformers classes built from the public `config.json` files, random weights) and the SAM 2 Hiera-B+ trunk (timm). It also counts YOLOX and Faster R-CNN detectors, which no row uses. Output `counts_part2.json`.
- `count_part3.py`: Cutie encoders (torchvision ResNets) and arithmetic for Cutie's object transformer and SAM 2's memory attention. Output `counts_part3.json`.
- `count_tflite.py`: MACs summed from tensor shapes in the released MediaPipe `.tflite` graphs (conv, depthwise, dense). Output `counts_tflite.json`.

## Single-object tracking

LaSOT test, 30 fps (LaSOT paper Table 1). Score is success AUC.

- SiamFC (2016). Architecture from SiamFC Table 1, with conv2/4/5 grouped as in AlexNet. Per frame: 3 search crops of 255x255 at 2.72 GMAC each, plus 8.0 MMAC cross-correlation, gives 8.17 GMAC. The exemplar branch is 0.46 GMAC once per video. LaSOT AUC 33.6 is from CPDTrack (NeurIPS 2024) Table 1. Which scale count the LaSOT run used is not stated, so 3 scales are assumed.
- SiamRPN++ R50 (2018). 48.9 G from LightTrack Table 3 (multiply-accumulates). LaSOT 49.6 from the SiamRPN++ paper.
- LightTrack-Mobile (2021). 0.53 G MAC (LightTrack Tables 2/3). LaSOT 53.8 is from MixFormerV2 Table 6.
- OSTrack-256/384 (2022). 21.5 / 48.3 GMAC with candidate elimination (OSTrack Table 3). The ViT-B backbone on 64+256 tokens without elimination counts at 29.26 GMAC against the published 29.0. LaSOT 69.1 / 71.1.
- MixFormer-22k (2022). 23.04 G (MixFormer Table 2, which swaps the MACs and params labels). LaSOT 69.2.
- MixFormerV2-B (2023). 22.5 G for the 8-layer token-head model (MixFormerV2 Table 1). LaSOT 70.6.
- MixFormerV2-S (2023). Estimated. There is no published figure, so the count is of a 4-layer, width-768, MLP-ratio-1 transformer on 2x49 + 196 + 4 tokens with full attention: 4.94 GMAC. This is an upper bound and excludes the box head. LaSOT 60.6.
- HiT-Tiny/Base (2023). 0.99 / 4.34 GMAC (HiT Table 1). LaSOT 54.8 / 64.6. The input sizes are assumed.
- GOTURN (2016). On GOT-10k, whose videos are 10 fps (GOT-10k Table 1). CaffeNet conv1-5 runs on two 227x227 crops, then three FC-4096 layers: 1.44 GMAC. AO 0.418 (GOT-10k Table 5).

VideoCube human comparison (Hu et al., "Nearing or surpassing", an anonymous ICLR submission PDF on the first author's site, sec. 2.2 and Table 2). 87 videos were played at 25 fps to 15 subjects (all computer-vision researchers), who tracked the target with a mouse cursor. The score is N-PRE at group level. People averaged 0.853 (best 0.891, worst 0.801). Machines: SiamFC 0.285, SiamRPN++ 0.662, MixFormer 0.766 (the best of 20). The paper does not name the MixFormer variant, so the 22k default is assumed. Rows are included only for trackers with a compute figure. KeepTrack (0.718), SiamRCNN (0.748), and the DiMP family have no compute figure. An earlier eye-tracking comparison on VideoCube (Hu et al. 2022, arXiv 2202.13073, Fig. 21) and a mouse-tracking test in CPDTrack (Fig. 4) give human numbers only in figures and are not used.

## Optical flow

Sintel frames are 1024x436 at 24 fps (Butler et al. 2012, sec. 3). The score is final-pass test end-point error.

- FlowNetS+ft (2015). Counted at 448x1024: 36.8 GMAC per pair. EPE 7.76 (FlowNet Table 2). The variational refinement (+v, 7.22) is excluded.
- PWC-Net+ (2018). 101.3 GMAC at 540x960 (SEA-RAFT Table 3), scaled by pixel count (x0.861). EPE 4.60.
- RAFT (2020). torchvision `raft_large` with 32 updates, the Sintel setting in RAFT's `evaluate.py`: 710 GMAC. This compares with SEA-RAFT's quoted 938 GMAC at 540x960, whose iteration count is unstated. EPE 3.18 (2-view). On KITTI 2015 (10 fps, 24 updates, 376x1248), RAFT counts 584 GMAC with Fl-all 5.10.
- RAFT-small. 208 GMAC. Only a zero-shot Sintel-train score exists (3.35).
- SEA-RAFT M/L (2024) and FlowFormer (2022). Published MACs at 540x960 (SEA-RAFT Table 3), scaled by pixel count. EPE 2.86 / 2.60 / 2.12.

## Monocular depth

NYU Depth v2 frame rate: the dataset page gives "between 20 and 30 FPS (variable over time)", so 25 is used and the input is marked estimated. KITTI is 10 fps.

- Eigen 2014, Eigen and Fergus 2015, FastDepth: MACs and delta1 from FastDepth Table I (2.06 / 23.4 / 0.37 GMAC).
- Laina 2016: 17.2 GMAC by layer count from the paper and its released code (ResNet-50 encoder 5.63, unpool-convolutions in the paper's fast form 8.39, other convolutions 3.2), with 63.5M parameters against the published 63.6M. FastDepth Table I gives 42.7 GMAC, which counts the unpool-convolutions on the zero-filled map. The paper's method avoids those multiplications, so the layer count is used. delta1 is from FastDepth Table I. The unpruned FastDepth network counts at 0.74 GMAC; the published 0.37 is after pruning.
- DPT-Hybrid: 127.6 GMAC at 384x384. The NYU fine-tuning resolution is not stated. delta1 0.904 (DPT Table 2).
- Depth Anything V2 Small/Large, metric fine-tuned. On NYU at 518x686: 83.7 / 903 GMAC, delta1 0.961 / 0.984. On KITTI at 518x1708: 321 / 2,847 GMAC, AbsRel 0.053 / 0.045 (DA-V2 Table 4). The KITTI resolution follows the shorter-side-518 convention and is an assumption; attention on 4,514 tokens dominates there.
- Monodepth2: ResNet-18 + decoder at 192x640, 8.01 GMAC, AbsRel 0.106 (Table 1, MS).

No depth row carries a comparison with people. Kubota and Fukiage (PLOS Comp. Biol. 2025) and Kubota et al. (arXiv 2512.08163) compared crowd-sourced depth judgments at 16 points per image with 69 depth networks, but per-model accuracies appear only in figures.

## Stereo (KITTI 2015, 10 fps, two cameras)

GC-Net and PSMNet are counted layer by layer with 192 disparities. GC-Net's Table 1 at 388x1240 gives 1,660 GMAC (unary towers 38, 3-D convolutions 1,621) and 2.84M parameters. The released PSMNet code at 384x1248 gives 675 GMAC (feature networks 2 x 106, 3-D hourglass 463) and 5.21M parameters against the published 5.22M. AANet (arXiv 2004.09548, Table 2) publishes 1,754 and 614 GMAC at 576x960, which agree to within about 20%. HITNet's Table 7 quotes 8,789 and 2,594 GMAC at 960x540, citing StereoDRNet. Those are 3.5 to 5 times higher and are not used. HITNet multi-scale uses 36 GMAC at 1280x384 (Table 7 caption). D1-all: 2.87 / 2.32 / 1.98 (HITNet Table 3). RAFT-Stereo and IGEV are better (1.82, 1.59), but no compute figure was found for them.

## Video object segmentation (DAVIS 2017 val, 480p at 24 fps)

The frame rate is from Cutie sec. 4.1. Validation has 59 objects in 30 videos (DAVIS 2017 Table 1).

- SAM 2 Hiera-B+. Trunk counted at 1024x1024: 319 GMAC. The memory attention is computed from the released `sam2.1_hiera_b+.yaml`: 4 layers, d=256, FFN 2048, cross-attention to 7 memories of 64x64 tokens at dim 64. That gives 303 GMAC per object. Per frame, 319 + 3.5 + 1.97 x 303 = 919 GMAC; the mask decoder and memory encoder are not counted. J&F 90.2 (SAM 2 Table 6).
- Cutie-base. ResNet-50 stages 1-3 count 27.1 GMAC per frame. The ResNet-18 mask encoder is 12.2 GMAC per object every 5th frame. The object transformer is estimated at 12.8 GMAC per frame. Total about 45 GMAC, with readout and decoder not counted. J&F 87.9.

## Phone and headset hand and body tracking

- MediaPipe Hands landmark model, Full/Lite: 0.331 / 0.146 GMAC per hand per frame on a 224x224 crop. The count comes from the released graphs. The palm detector runs only when tracking is lost: 0.34 / 0.28 GMAC. Per the model card, MNAE was 10.09% / 12.02% over 700 photos from 14 regions, against 6.0% when five annotators re-annotated the validation set. The released Full graph has 2.7M weights against 1.98M in the 2020 paper; the count is of the released model the card describes.
- BlazePose GHUM 3D landmark model, Full/Lite: 0.386 / 0.198 GMAC on a 256x256 crop. PDJ was 91.8 / 87.0 against 97.5 for two annotators (model card). The paper's "6.9 MFlop / 2.7 MFlop" cannot be right for 3.5M / 1.3M parameters. The paper's own human check gives 97.2 PCK against BlazePose Full at 84.1 on its AR set.
- The 30 fps camera rate for both is assumed; neither the papers nor the model cards state it.
