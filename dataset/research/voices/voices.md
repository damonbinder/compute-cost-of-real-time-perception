# Voices: compute and input per second of audio

This note derives the 38 Voices rows, on 12 tasks. 34 are counted in code (Gaussian-mixture systems with a stated configuration are counted by formula in the same script) and 4 are estimated: Gaussian-mixture systems where the frame rate or feature size had to be assumed or a stage was left out (the VoxCeleb1 GMM-UBM, JFA, MITLL GMM-MMI, and Wester's detectors). Every row is scored offline on recordings, and every figure is per second of audio.

The rows cover four kinds of judgement: whether two recordings are the same speaker (VoxCeleb1, plus two listening studies), which language is spoken (NIST LRE 2007 with a listener benchmark, and VoxLingua107), which emotion an actor portrays (CREMA-D, RAVDESS, EmoDB, each with a listener study), and whether speech is real or synthetic (one 2015 listening test, ASVspoof 2019 and 2021, and a 2023 deepfake listening study).

## How compute was counted

`count_voices.py` builds each network without weights and counts multiply-accumulates with fvcore. Its output is `count_output.txt`. FLOP = 2 × MAC throughout. Speaker networks come from the WeSpeaker model code, the anti-spoofing networks from the AASIST repository (which also holds RawNet2), and the self-supervised encoders from their Hugging Face configs through `transformers`. The VoxCeleb1 VGG-M, the Cai et al. LRE07 ResNet, Light-SERNet and the LFCC-LCNN-LSTM were rebuilt from their papers' layer tables or code. Recurrent layers are counted by formula (fvcore skips them). WavLM's attention products run inside `F.multi_head_attention_forward`, which fvcore misses, so 2 × T² × D per layer is added by formula. Gaussian-mixture systems are counted as two MACs per dimension per Gaussian per frame, scoring each frame against every model the system compares.

Compute per second is compute for one recording as evaluated divided by its length. For conv and TDNN networks this barely depends on length. Two cases do depend on it. The EmoBox Whisper extractor pads every clip to Whisper's 30 s window, so one 1.14e12-MAC encoder pass is charged to each 2.6-3.8 s clip. And the anti-spoofing networks take fixed 4.0 or 4.04 s windows, so their compute is divided by the window.

Counts against published figures:

| Network | Counted | Published | Unit as published |
|---|---|---|---|
| WeSpeaker XVEC, 200 frames | 5.31e8 | 0.53e9 | "Flops" (MACs) |
| WeSpeaker ECAPA C=512, 200 frames | 1.04e9 | 1.04e9 | "Flops" (MACs) |
| WeSpeaker ECAPA C=1024, 200 frames | 2.65e9 | 2.65e9 | "Flops" (MACs) |
| WeSpeaker ResNet34, 200 frames | 4.54e9 | 4.55e9 | "Flops" (MACs) |
| WeSpeaker ResNet293, 200 frames | 2.79e10 | 2.81e10 | "Flops" (MACs) |
| WeSpeaker CAM++, 200 frames | 1.14e9 | 1.15e9 | "Flops" (MACs) |
| ECAPA C=1024, 3 s | 3.98e9 | 3.96e9 | CAM++ paper Table 3 "FLOPs" |
| CAM++, 3 s | 1.71e9 | 1.72e9 | CAM++ paper Table 3 "FLOPs" |
| Light-SERNet, 3 s | 3.19e8 FLOP | 3.22e8 | MFLOPs (true FLOPs) |
| Cai et al. CNN, parameters | 1.36M | about 1.35M | parameters |

The WeSpeaker README "Flops" and the CAM++ paper's "FLOPs" are multiply-adds, which these counts confirm. AASIST, AASIST-L, RawNet2, LFCC-LCNN, the VGG-M CNN and the self-supervised encoders have no published operation count. The Whisper encoder checked by hand: projections and MLP 9.44e11, attention 1.84e11 and conv stem 8.9e9 come to 1.137e12, against 1.1375e12 counted.

## Input

Spectrogram, filterbank, MFCC, LFCC and SDC front ends are mechanical, so input is the feature values fed per second. Features are counted as fed, deltas included (for example 60 LFCC values per 10 ms frame). The self-supervised encoders learn their front end on the waveform, so their input is 16,000 samples per second. AASIST and RawNet2 open with fixed (not learned) sinc band-pass filters. That stage has no learned weights, so it is treated as mechanical and its multiply-adds (5.8e8 per 4.04 s for AASIST, 1.05e9 per 4 s for RawNet2) are left out of the total and written in `non_network_compute`. It produces more values than the audio holds (681,000 a second for RawNet2 from 16,000 samples), and a mechanical step cannot add input, so the input of these rows is the audio samples. The same holds for the VoxCeleb1 VGG-M's 512-bin spectrogram. Raw audio is 16 kHz × 16 bits for everything except the 8 kHz telephone tasks (NIST SRE08, LRE07, and the UCLA study, which downsampled to 8 kHz).

## People and what the comparisons show

**Speaker verification.** [Afshan et al. (2020)](https://arxiv.org/abs/2008.03617) played 3 s read sentences from 40 female talkers to 30 listeners aged 17-21, 24 of them native American English speakers, and scored a Kaldi x-vector/PLDA system on the same pairs. Native listeners had 6.96% EER on read-read pairs against the machine's 14.35%. So this x-vector system (5.1e8 FLOP/s) is below the listeners. [Hautamäki et al. (2010)](https://www.isca-archive.org/interspeech_2010/hautamaki10_interspeech.pdf) gave 40 NIST SRE 2008 trials to 36 non-native-English speech and computing researchers. A JFA system made 20% errors against 22% for the listeners' majority vote and 33.3% for the average listener. The trials were picked with an automatic fusion system's scores, and the JFA compute is estimated (feature dimension not given), at about 3.7e7 FLOP/s. No listener study on VoxCeleb1 was found. Its rows run from a GMM-UBM at 1.1e7 FLOP/s and 15.0% EER to ResNet293 at 2.8e10 FLOP/s and 0.43%.

**Language identification.** [Orr and van Leeuwen (2009)](https://www.isca-archive.org/interspeech_2009/orr09_interspeech.pdf) ran 108 students and faculty in Berkeley and Utrecht on the 10 s LRE07 condition, one target language per session. Cdet was 2.05% for listeners native in the target language, 3.00% for fluent non-natives, 5.44% for fair non-natives, and 28.0% with no exposure. No system in the rows reaches the native level. The thin ResNet of [Cai et al. (2018)](https://arxiv.org/abs/1804.05160) reaches Cavg 2.49% at 9.1e8 FLOP/s, better than fluent non-natives. The MITLL GMM-MMI system (5.90%, about 6.2e7 FLOP/s estimated) is at the fair-non-native level.

**Emotion.** All three human levels are measured on the same recordings, but separately, and the scoring differs slightly. The CREMA-D level is computed from the released ratings (`cremad_human.py`): 39.2% of 73,254 voice-only responses by 2,443 crowd-sourced raters matched the intended emotion. The median logged response time was 5.6 s. For RAVDESS audio-only speech, 247 Toronto undergraduates scored 0.58 (normal intensity) and 0.67 (strong), weighted here to 62.2%. For EmoDB, 20 listeners averaged 86.1% over the seven emotions on the recorded set. The released corpus keeps only utterances that more than 80% of listeners recognised, so this human level is biased low. Machine scores are EmoBox unweighted accuracy with frozen encoders on speaker-independent folds ([Ma et al. 2024](https://arxiv.org/abs/2406.07162)), plus [Light-SERNet](https://arxiv.org/abs/2110.03435) on EmoDB under 10-fold cross-validation. Every encoder from wav2vec 2.0 base up (1.4e10 FLOP/s) beats the CREMA-D raters. On RAVDESS the cheapest above the listeners is HuBERT base (65.4%, 1.4e10 FLOP/s), and WavLM base sits a point below. On EmoDB, Light-SERNet (94.2%) beats the 86.1% at 1.06e8 FLOP/s on 2,500 MFCC values per second.

**Real versus synthetic speech.** [Wester et al. (2015)](https://www.cstr.ed.ac.uk/downloads/publications/2015/wester:human:IS2015.pdf) tested 30 paid native English listeners in a booth on 13 SAS/ASVspoof 2015 spoofing systems. At 16 kHz the listeners misclassified 12.48% of human samples and 8.43% of spoofed ones. A fused pair of 1024-component GMM detectors misclassified 0.30% and 7.82%, at about 8.8e7 FLOP/s (estimated, frame rate assumed). The detector is better on every system except the unit-selection voice. In [Müller et al. (2021)](https://arxiv.org/abs/2107.09667), 472 online players faced RawNet2 on silence-trimmed ASVspoof 2019 LA clips. The authors say the model "performs similarly" to the players, whose accuracy plateaued at 80%. They print no overall model accuracy. In [Mai et al. (2023)](https://doi.org/10.1371/journal.pone.0285333), 529 Prolific participants reached AUROC 73.8% on VITS fakes of two single-speaker corpora. An LFCC-LCNN trained in domain reached 100% (1.7e8 FLOP/s, counting the Wang and Yamagishi architecture). Out of domain it reached 25.3%.

## Choices that set the rows

- Frame rate where a paper gives only the window length: 10 ms hop (Kaldi, SpeechBrain and WeSpeaker default). Rows marked input `estimated`.
- JFA feature size in Hautamäki et al.: 60 dimensions assumed, compute `estimated`. Only the frame-level UBM and statistics are counted.
- Wester et al. GMM detector: two GMMs (human and spoof) per feature stream, 100 frames/s.
- Compute of GMM systems: full scoring of every Gaussian (except MITLL's stated top-50), with MAP adaptation and enrolment ignored.
- Müller et al. RawNet2: Tak et al.'s published configuration assumed. Performance marked "match" on the authors' own statement, with the score left blank.
- Mai et al. LFCC-LCNN: counted as Wang and Yamagishi's LCNN-LSTM-sum (the ASVspoof 2021 baseline family), at 16 kHz.
- VoxCeleb1 per-second compute: divided by the 8.2 s mean utterance. Scores are WeSpeaker's best row per model, since AS-Norm, QMF and large-margin fine-tuning add negligible inference compute. The plain-cosine EER is in `score_text`.
- EmoBox per-second compute: mean clip length from EmoBox Table 1 (hours ÷ clips). Whisper is charged a full 30 s window per clip because the EmoBox code pads to it.
- HuBERT base: counted as wav2vec 2.0 base (same architecture).
- Human level for LRE07: listeners native in the target language, with the other proficiency groups in `human_baseline`.
- RAVDESS human level: the N-weighted mean of the normal and strong audio-only speech scores.
- EmoDB human level: the mean of the seven per-emotion rates on the pre-selection set, flagged as biased low. Comparisons to it are kept.
- Feature vectors with deltas or SDC: counted as fed, not reduced to the static coefficients.
- Sample precision of NIST telephone audio: 16 bits (not stated in the sources opened).
