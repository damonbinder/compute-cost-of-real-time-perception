# Non-speech sounds: compute and input per second of audio

This note derives the 34 Non-speech sounds rows, on 13 tasks: everyday sounds (ESC-50, ESC-10, AudioSet tagging, and DCASE 2016 acoustic scenes), animal sounds (mosquito detection, and bird species from frozen embeddings), body sounds (valvular heart disease on OxVALVE and murmurs on PhysioNet 2022), and music (a binaural spatial scene, OpenMIC instruments, GTZAN genre and beat tracking, and MAESTRO piano transcription). `count_sounds.py` counts the networks, and its output is in `count_output.txt` and `count_results.json`. Each row's `compute_basis` and `input_basis` says where in the source its numbers come from. Every row is scored offline on recordings, and every figure is per second of audio.

29 rows are counted in code (fvcore, or an explicit formula for transformers and recurrent layers) and 5 are estimated (the random forest, the DCASE GMM baseline, the OxVALVE detector, the beat tracker, and the mosquito detector, whose network is counted but whose window step is assumed). No row rests on a published figure alone.

## Cheapest system at or above a measured human level

| Task | People | Human level | Cheapest system at or above it | Score | FLOP/s | Input numbers/s | Input bits/s |
|---|---|---|---|---|---|---|---|
| ESC-50 | crowdworkers | 81.3 | EfficientAT mn04 | 93.2 | 2.43e7 | 12800 | 204800 |
| ESC-10 | crowdworkers | 95.7 | Micro-ACDNet | 96.25 | 5.98e7 | 20000 | 320000 |
| DCASE 2016 scenes | online listeners | 54.4 | MFCC + GMM baseline | 77.2 | 2.88e6 | 3000 | 48000 |
| Mosquito detection | 3 experts (F1) | 0.842 | wavelet CNN + median filter | 0.854 | 4.63e8 | 8000 | 128000 |
| Valvular disease, OxVALVE | 14 GPs | sens 62, spec 64 | VHD Detector (estimated) | AUROC 0.83 | 1.75e7 | 2000 | 32000 |
| Binaural music scene | 48 screened listeners | 59.7 | none (CNN about 55 on unseen rooms) | — | 1.14e8 | 29914 | 478629 |

Input bits per second are `new_input_numbers_per_second` × 16. The DCASE baseline beats the 54.4% of online listeners and matches the 77.1% of the trained expert. The mosquito CNN beats the mean expert and matches the best one (0.856). On the binaural music task the CNN beats the 42.5% of all 212 listeners but is significantly below the screened listeners on rooms it did not see in training. On rooms it had seen, it scores 81.7%.

## How compute was counted

FLOP = 2 × MAC throughout, per second of audio: compute for the recording as evaluated (all crops and windows) divided by its length. Networks were built without weights from the authors' code where it exists (ACDNet, PANNs, EfficientAT, Onsets and Frames hyperparameters, YAMNet and VGGish layer definitions, Perch config), and otherwise from the papers' layer descriptions. fvcore counted convolutions and linear layers. Transformers (AST, BEATs) used the formula from the vision collection, which counts the attention products that fvcore misses. It comes out 4.1% above fvcore on ViT-B/16, which is exactly those products. GRUs and LSTMs were counted as 3 (or 4) × hidden × (input + hidden) per step and direction.

Mechanical front ends (STFT, mel filterbank, MFCC, wavelet transform) are not counted, as image resizing is not counted for a vision network. Where that matters, `non_network_compute` says so. The random forest's MFCC front end (about 3e7 FLOP/s) is far larger than the forest. The mosquito CNN's 256-scale wavelet transform is probably comparable to its network.

Counts against published figures:

| Network | Counted MAC | Published |
|---|---|---|
| EnvNet-v2, one crop | 1.619e9 | 1620 M "FLOPs" (ACDNet paper Table 6) |
| ACDNet, one crop | 5.448e8 | 544 M "FLOPs" |
| Micro-ACDNet, one crop | 1.495e7 | 14.82 M "FLOPs" |
| YAMNet, one 0.96 s patch | 6.917e7 | 69.2 M multiplies |
| EfficientAT mn04, 10 s | 1.203e8 | 0.11 G MACs |
| EfficientAT mn10, 10 s | 5.639e8 | 0.54 G MACs |
| PANNs MobileNetV1, 10 s | 7.525e8 | 3.614e9 multi-adds |
| PANNs CNN14, 10 s | 2.007e10 | 42.22e9 multi-adds |

The ACDNet paper's "FLOPs" are multiply-adds, since its EnvNet-v2 figure equals the MAC count here. The PANNs figures are about twice the counts here (2.1× for CNN14). They appear to count multiplies and adds separately, and to include the STFT layers, which PANNs implements as convolutions. The rows use the counts here. The Zielinski CNN's pooling sizes are not printed. The ones assumed reproduce the stated 5 × 5 final map and give 8.19 M parameters, against the paper's "more than 8 million".

## The human comparisons

- ESC-50 and ESC-10 ([Piczak 2015](https://www.karolpiczak.com/papers/Piczak2015-ESC-Dataset.pdf), Sec. 3.1): paid CrowdFlower workers, pre-screened and checked with test questions, chose a label from the list of 50 (or 10). That is about 4,000 judgments per dataset, roughly two per ESC-50 clip and a dozen per ESC-10 clip. They scored 81.3% and 95.7%. The machines were scored by 5-fold cross-validation on the same clips.
- DCASE 2016 acoustic scenes ([Mesaros et al. 2017](https://toni-heittola.github.io/pubs/mesaros-waspaa2017-humans-vs-machines-asc.pdf)): 87 online participants, including challenge entrants, did a familiarization stage and then labelled 30 evaluation clips each, 2,610 answers in all. They scored 54.4% (60.4% for those living in Finland). One research assistant, who had recorded and annotated the data, scored 77.1% on the 262 clips he had not recorded himself.
- Mosquito detection ([Kiskin et al. 2017](https://arxiv.org/abs/1705.05180), Table 2): four experts labelled the same recordings. The most accurate set is the gold standard, and the other three scored F1 0.819, 0.856 and 0.852.
- Valvular heart disease, OxVALVE ([npj Cardiovascular Health 2026](https://www.nature.com/articles/s44325-026-00103-y)): 14 UK GPs heard the same recordings online over headphones. By majority vote they reached 62% sensitivity and 64% specificity, against 72% and 82% for the algorithm, which beat 13 of the 14 on Youden index and tied the 14th.
- Binaural music scenes ([Zieliński et al. 2020](https://www.mdpi.com/2076-3417/10/17/5956)): 212 listeners, 70% of them naive, classified 30 excerpts each, in labs or online on their own headphones. All of them together scored 42.5%. The 48 who passed post-screening scored 59.7%, after two room sets were dropped.

## Choices that set the rows

1. The sample rate is the one the system takes in after mechanical resampling. `raw_audio_bits_per_second` uses that rate × 16 bits, except where the dataset's own format was kept (DCASE 2016: the 44.1 kHz, 24-bit binaural files; Zieliński: the 48 kHz, 24-bit stereo files).
2. Derived features that are fed (deltas, the mid and side spectrograms) count as input numbers. Summary statistics of a mechanical front end (the random forest's 26 numbers per clip) are the input.
3. Mechanical front-end compute is not counted, even where it exceeds the classifier. It is noted in `non_network_compute`.
4. Where the source gives two human levels, `human_baseline` holds the larger group (DCASE: all listeners, 54.4). The other level is in `human_source` and the notes. On the binaural music task the comparison is between the screened listeners and the unseen-room score, because the listeners had not heard those rooms before.
5. Mosquito CNN: one 320 ms window per 32 ms feature frame, since the paper scores at feature resolution. Non-overlapping windows would make it 10 times cheaper (4.6e7 FLOP/s).
6. Piczak ConvNet: segments every 10 frames for "90% overlap", with no deduction for discarded silent segments. This is an upper figure.
7. Valenti CNN: "same" padding, which makes the final 4-band pooling come out evenly. Dong CNN and the mosquito CNN: valid padding (not stated).
8. Zieliński CNN: pool sizes (2,3), (2,3), (2,2), (2,2) chosen to match the printed 5 × 5 final map and the 8 million parameters.
9. Böck and Davies TCN (estimated): conv front counted from Fig. 1, and the TCN taken as one MAC per remaining weight per frame (116,302 − 8,640 parameters). Their DBN decoding is not counted.
10. OxVALVE VHD Detector (estimated): the network of the PhysioNet 2022 winner it builds on, since its own re-tuned sizes are unpublished.
11. Random forest (estimated): tree depth taken as 15. The count is comparisons, not multiply-adds.
12. The GTZAN genre CNN's "human-level 70%" cites a listener study on different music, so the row says "not measured".
13. BEATs's ESC-50 98.1% comes from a model that was also fine-tuned on supervised AudioSet first; it is kept as published.
