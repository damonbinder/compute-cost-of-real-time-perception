# Watching video: compute and input per second of video

This note derives 33 rows on watching video. Twenty are counted in code, 10 use the paper's published multiply-add figure, and 3 are estimated. Nine carry a comparison with people. In five the people were measured in the row's own sources: three lipreading rows (LipNet, Watch-Attend-Spell, V2P), the DFDC deepfake winner, and R3DCNN on hand gestures. The machine is above the people in each of these except gestures, where R3DCNN on colour video scores 74.1% against 88.4%. In the other four (Something-Something V1, LRS3, online gesture detection, and UCF-Crime) a person's score on the benchmark was found separately, and `person-level/person-level-video.md` derives it.

Every row is an offline benchmark. The clock is the video's own duration, and compute covers the clip as evaluated, all views and crops included. The MoViNet stream rows process one frame at a time with cached state, and the gesture row of Köpüklü et al. runs as a sliding window over the stream. All the rest score whole clips. FLOP = 2 × multiply-accumulates throughout. The X3D, SlowFast, MoViNet, TimeSformer, VideoMAE and TSM papers all print multiply-adds under the name "FLOPs". The counts confirm this: they match those figures, as shown below.

## How the counting was done

`count_video.py` builds each network without weights and counts it with fvcore. Its output is in `count_output.txt`. SlowFast and X3D come from pytorchvideo 0.1.5, and EfficientNet-B7 and GoogLeNet from timm and torchvision. All the others are rebuilt from the papers' layer tables.

fvcore skips recurrent layers. It also skips the attention products in timm's ViT, which calls `scaled_dot_product_attention`. On ViT-B/16 the formula comes out 4.1% above fvcore, and the gap is exactly the 12 × 2 × 197² × 768 attention MACs. So the transformers are counted with an explicit formula (qkv, projection, MLP, and attention scores and sums), and the LSTMs and GRUs as 4 (or 3) × hidden × (input + hidden) per step and direction.

The counts against the published figures, in MACs per view:

| Network | Counted | Published |
|---|---|---|
| SlowFast 8×8 R50, 256 px | 6.61e10 | 6.57e10 |
| X3D-XS, 4×160 | 6.26e8 | 6.0e8 |
| X3D-M, 16×256 | 6.39e9 | 6.2e9 |
| X3D-L, 16×312 | 1.89e10 | 1.837e10 |
| I3D, 64×224 | 1.113e11 | 1.08e11 |
| VideoMAE ViT-B / L / H | 1.803e11 / 5.968e11 / 1.191e12 | 1.80e11 / 5.97e11 / 1.192e12 |
| TimeSformer, 8×224 | 1.955e11 | 1.97e11 |
| TimeSformer-L, 96×224 | 2.376e12 | 2.38e12 |
| EfficientNet-B7, 600 px | 3.83e10 | 3.7e10 |

The MoViNet paper prints 216 GFLOPs for I3D on 250 frames. That is half of the count here, 4.35e11, and it conflicts with the 108 G per 64 frames printed in the SlowFast paper, which the count matches. The I3D row uses the count.

Input: the frames as fed, counted at the network's input size. Two kinds of overlap could count a pixel more than once. Where several spatial crops overlap, `new_input_numbers_per_second` counts their union once, as one resized frame. Where temporal clips overlap, distinct frames are counted once. Kinetics source resolutions and frame rates vary, and the sources do not state them, so the 3-crop rows assume a 16:9 frame. Those rows are marked `estimated` on input. `input_numbers_per_pass` counts every view in full.

## Action recognition

**C3D, UCF101, 2014.** [Tran et al.](https://arxiv.org/abs/1412.0767) Sec. 4 builds the 4096-d video descriptor by averaging fc6 over 16-frame clips with an 8-frame overlap; a linear SVM scores 82.3% on UCF101 (Table 3, 1 net). The input is 112 × 112 crops of frames resized to 128 × 171. UCF101 runs at 25 fps with clips averaging 7.21 s ([Soomro et al. 2012](https://arxiv.org/abs/1212.0402), dataset table). C3D up to fc6 costs 3.853e10 MAC per clip, and at 3.125 clips/s that is 2.41e11 FLOP/s.

**I3D RGB, Kinetics-400, 2017.** [Carreira and Zisserman](https://arxiv.org/abs/1705.07750) run the model convolutionally over all 250 frames (25 fps, about 10 s) on 224 center crops (Sec. 2.6, Table 1). RGB I3D pretrained on ImageNet then Kinetics scores 71.1% on the test set (Tables 2 and 3). The inflated Inception-v1 is rebuilt from Fig. 3: 4.354e11 MAC per video, or 8.71e10 FLOP/s.

**SlowFast, 2019.** In Table 2 of [Feichtenhofer et al.](https://arxiv.org/abs/1812.03982), 8×8 R50 scores 77.0% at 65.7 G × 30 views (counted: 6.607e10 per view), and 16×8 R101+NL scores 79.8% at 234 G × 30 (published only). Each view is 10 clips × 3 crops of 256. The Fast pathway reads every second frame of a 64-frame window, and the ten windows overlap across a 10 s clip. So distinct frames are counted at the source rate, taken as 30 fps (an estimate; not stated).

**X3D, 2020.** Table 4 of [Feichtenhofer (2020)](https://arxiv.org/abs/2004.04730) gives X3D-M 76.0% at 6.2 G × 30 and X3D-XL 79.1% at 48.4 G × 30, both on Kinetics-400 val. Table 2 gives X3D-XS 68.6% at 0.60 G per clip with 10-Center testing. The pytorchvideo configs fix the inputs: XS is 4 frames at stride 12 and 160 px; M is 16 frames at stride 5 and 224 px, with 256-px crops for 3-crop testing. XS and M are counted. XL uses the published figure.

**MoViNet, Kinetics-600, 2021.** [Kondratyuk et al.](https://arxiv.org/abs/2103.11511) Table 2 (base models) gives A0 71.5% at 2.71 G for 50 frames at 5 fps and 172 px, and A6 with AutoAugment 84.8% at 386 G for 120 frames at 12 fps and 320 px. Table 3 (stream models) gives A0-Stream 70.3% at 2.73 G, A2-Stream 76.5% at 10.4 G and 224 px, and A5-Stream 82.0% at 282 G, 320 px and 12 fps. All of these are GFLOPs per 10 s video. The paper's own reproduction of X3D-M as 186 = 6.2 × 30 shows these are multiply-adds. Table 6 gives A0-Stream a CPU time of 3.7 ms per frame. These rows are published, not counted.

**TimeSformer, 2021.** In [Bertasius et al.](https://arxiv.org/abs/2102.05095), the base model reads 8 frames at 224 px and scores 78.0% with ImageNet-21K pretraining, at 0.59 TFLOPs for 3 spatial crops (Table 3). TimeSformer-L reads 96 frames and scores 80.7% at 7.14 T (Table 5). The divided-attention formula gives 1.955e11 and 2.376e12 MAC per view, which matches both.

**VideoMAE, 2022.** In [Tong et al.](https://arxiv.org/abs/2203.12602) Table 7, Kinetics-400 is tested with 5 clips × 3 crops of 16 frames at stride 4, and ViT-B/L/H score 81.5, 85.2 and 86.6%. On Something-Something V2, ViT-L scores 74.3% with 16 frames and 2 × 3 views (Table 6). With 2 × 16 × 16 tubelets there are 1,568 tokens, and the counts match the published 180, 597 and 1,192 G. No average duration was found for SSv2. That row uses Something-Something V1's 4.03 s ([Goyal et al. 2017](https://arxiv.org/abs/1706.04261), Table 1), and the row is marked estimated.

**TSM, Something-Something V1, 2018.** [Lin et al.](https://arxiv.org/abs/1811.08383) Table 2 uses one center-crop clip of 8 frames at 224: 33 G per video and 45.6% val. The temporal shift adds no multiply-adds. V1 videos average 4.03 s, giving 1.64e10 FLOP/s. The paper's online uni-directional TSM is not a separate row, because the paper gives no accuracy for the MobileNet-V2 version it times on Jetson Nano.

**InternVideo2-6B, 2024.** [Wang et al.](https://arxiv.org/abs/2403.15377) Table 2 gives 92.1% on Kinetics-400 at 16 × 224, and Table 20 gives the ViT-6B: width 3200, 48 layers, MLP 12800, patch 14, and 2048 tokens for 8 frames. The repository's [K400 fine-tuning script](https://github.com/OpenGVLab/InternVideo/blob/main/InternVideo2/single_modality/scripts/finetuning/full_tuning/k400/6B_ft_k710_ft_k400_f16.sh) sets sampling rate 8 and 4 segments × 3 crops at test. The formula gives 2.933e13 MAC per view of 4,097 tokens. The attention-pooling head is left out. Twelve views come to 7.04e13 FLOP/s. Only the vision encoder produces this score.

## Lipreading

**LipNet, GRID, 2016.** [Assael et al.](https://arxiv.org/abs/1611.01599): 3 s videos at 25 fps; 100 × 50 mouth crops; 11.4% WER on unseen speakers (Table 2). Three hearing-impaired lipreaders trained on 10 minutes of GRID video, then transcribed 300 unseen-speaker videos, at a mean of 47.7% WER (Sec. 4.3). Table 3 lists stride 2 for every convolution, but its printed input sizes show downsampling only in conv1. The count follows the printed sizes, which gives the larger count: 5.03e9 MAC for the convolutions plus 3.2e8 for the GRUs, or 3.56e9 FLOP/s. The dlib face and landmark tracking that cuts the crop is not counted.

**Watch, Attend and Spell, LRS, 2016.** [Chung et al.](https://arxiv.org/abs/1611.05358) Table 5 gives 50.2% WER lips-only with curriculum learning, scheduled sampling and beam search. A professional lipreader scored 73.8% WER, or 87.6% counting the samples they declined (Sec. 5.2). Fig. 2 prints the ConvNet's kernel sizes and widths but not its strides, and the LRW paper it was initialised from ([Chung and Zisserman 2016](https://www.robots.ox.ac.uk/~vgg/publications/2016/Chung16/chung16.pdf)) does not print them either. VGG-M strides are assumed, so the row is estimated: 3.56e8 MAC per frame at 25 Hz, or 1.79e10 FLOP/s. The character decoder is left out.

**V2P, YouTube, 2018.** [Shillingford et al.](https://arxiv.org/abs/1807.05162) Table 5 gives the layers on 128 × 128 RGB crops, with no spatial padding. The convolutions are 4.19e8 MAC per frame and the three Bi-LSTMs of 768 are 4.7e7. Frame rates between 23 and 30 fps are kept, and 25 is used, which gives 2.33e10 FLOP/s. V2P scores 40.9% WER. Professional lipreaders scored 92.9% without context and 86.4% with it, on whole-head clips from the test set (Table 2). The face tracking and the FST decoder are not counted.

**LRW word models, 2020.** [Ma et al.](https://arxiv.org/abs/2007.06504) Table 3 counts multiply-adds on a 29-frame sequence of 88 × 88 pixels. ResNet-18 + MS-TCN scores 85.3% at 10.31 G. The distilled ShuffleNet v2 0.5× + TCN scores 79.9% at 0.58 G. LRW clips are 1.16 s.

**Auto-AVSR, LRS3, 2023.** [Ma et al.](https://arxiv.org/abs/2303.14307) report 19.1% WER visual-only. The architecture is in Sec. 3.3: a ResNet-18 front-end, then a Conformer with 12 layers of width 768 (170.9M parameters), then a 6-layer Transformer decoder (64.5M). The front-end, with a 3D stem on 88 × 88 frames, counts at 3.17e8 MAC per frame. The Conformer is taken as one MAC per weight per frame, 1.71e8. The decoder and beam search are left out, so 2.44e10 FLOP/s is a lower figure, and the row is estimated.

## Sign language

**WLASL I3D, 2019.** [Li et al.](https://arxiv.org/abs/1910.11006) report 32.48% top-1 on WLASL2000 (Table 3), using all frames at test and 224 crops. Videos average 2.41 s. The frame rate is not stated, and 25 fps is assumed. At 1.74e9 MAC per frame (the I3D count), that is 8.7e10 FLOP/s.

**Sign Language Transformers, PHOENIX14T, 2020.** [Camgöz et al.](https://arxiv.org/abs/2003.13830) report 24.49% WER for recognition (Table 2) from frame features of the pretrained CNN of their ref. [39], followed by a 3-layer, 512-wide transformer. Its CNN is taken as GoogLeNet at 224 (1.5e9 MAC per frame), at 25 fps, so the row is estimated.

## Gestures

**R3DCNN, nvGesture, 2016.** [Molchanov et al.](https://openaccess.thecvf.com/content_cvpr_2016/papers/Molchanov_Online_Detection_and_CVPR_2016_paper.pdf) feed C3D with non-overlapping 8-frame clips at 112 × 112, with the last temporal pooling removed (Sec. 3). On colour video it scores 74.1% (Table 2). Six people who had learned the 25 gestures labelled the same 482 test videos from the colour video, viewing each once, and scored 88.4%. The sensors record at 30 fps, but the stored videos have 80 frames each. Taking 30 fps as fed gives 1.93e10 MAC per clip and 1.45e11 FLOP/s.

**Köpüklü et al., real-time gestures, 2019.** [Köpüklü et al.](https://arxiv.org/abs/1901.10323) run a ResNet-10 detector on the last 8 depth frames and a ResNeXt-101 classifier on the last 32, both with stride 1 (Table I, Sec. III). They report 77.39% Levenshtein accuracy on the nvGesture stream. Counted: 6.36e8 MAC for the detector and 1.347e10 for the classifier. With both running at 30 fps that is 8.46e11 FLOP/s, and with the detector alone 3.8e10. The paper does not say what share of the time the classifier is active.

## Deepfake detection

**DFDC winner, 2020.** The [winning repository](https://github.com/selimsef/dfdc_deepfake_challenge) runs seven EfficientNet-B7 checkpoints on face crops resized to 380 px from 32 frames per video, after MTCNN on half-size frames. Counted: B7 at 380 px is 1.53e10 MAC, and the MTCNN P-Net pyramid on 960 × 540 is 6.5e8. DFDC clips are 10 s, mostly 1080p ([Dolhansky et al. 2020](https://arxiv.org/abs/2006.07397)), giving 6.92e11 FLOP/s for one face. [Groh et al. (2022)](https://arxiv.org/abs/2105.06496) call this model the "leading model". On 50 holdout videos it scores 80%, against 66% for recruited participants and 69% for others on the same videos. It scores 65% on the full 4,000-video holdout.

## Sports, surveillance

**TrackNet, 2019.** [Huang et al.](https://arxiv.org/abs/1907.03698) Table II: VGG-16 front, DeconvNet-style decoder, 256-way per-pixel softmax, 3 stacked frames at 640 × 360 from 1280 × 720, 30 fps broadcast. Precision 99.7%, recall 97.3%, F1 98.5% (Table V). Padding 1 is used where the table prints 2. Counted 2.69e11 MAC per frame, 1.62e13 FLOP/s.

**UCF-Crime anomaly detection, 2018.** [Sultani et al.](https://arxiv.org/abs/1801.04264) Sec. 5.1: frames at 240 × 320 and 30 fps, C3D fc6 features for every 16-frame clip, then a 4096-512-32-1 MLP; frame-level AUC 75.41 (Table 3). C3D's standard 112 crop assumed.
