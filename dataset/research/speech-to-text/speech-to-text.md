# Speech to text, keywords and signals: compute and input per second of audio

This note derives the 93 rows for transcribing speech (72 rows on four test sets) and for spotting keywords and other signals (21 rows on six). Every row is scored offline on recordings, and every figure is per second of audio.

| Task | Rows | Human level measured |
|---|---|---|
| LibriSpeech test-clean | 26 | yes |
| LibriSpeech test-other | 26 | yes |
| Hub5'00 Switchboard | 10 | yes |
| Hub5'00 CallHome | 10 | yes |
| Speech Commands v1, 12 classes (Hello Edge split) | 4 | no |
| Speech Commands v1, 12 classes | 6 | no |
| Speech Commands v2, 12 classes | 6 | yes, by the author's self test |
| Speech Commands v2, 35 classes | 1 | no |
| Hey Snips wake word | 3 | no |
| Morse code by ear (synthetic, single words) | 1 | no |

Of the 93 rows, 58 are counted in code and 15 use a published figure (the six Squeezeformers on two LibriSpeech splits and the three Hey Snips models). The 20 Switchboard and CallHome rows are marked estimated. Their networks are counted in code, but at the mean segment length rather than real per-segment durations, and the Tüske et al. encoders and decoders are partly reconstructed.

## The cheapest systems at a person's level

On LibriSpeech, people score 5.83% WER on test-clean and 12.69% on test-other. Two small CTC models beat both by a wide margin at about 5e8 FLOP per second of audio. Squeezeformer-XS scores 3.74 and 9.09 at a published 15.8 GFLOP per 30 s input, or 5.3e8 FLOP/s. Citrinet-256 scores 3.78 and 9.6 at a counted 5.4e8 FLOP/s. The published Squeezeformer figure is for 30 s inputs, and LibriSpeech utterances average 7.4 s (test-clean) and 6.5 s (test-other), so its attention share on the test set is smaller and the real figure somewhat lower. Citrinet has no attention, so its figure does not depend on length. Both read 80 log-mel values every 10 ms (for Squeezeformer the 80 is assumed; the paper does not say), which is 8,000 numbers or 128,000 bits per second, from 16 kHz 16-bit audio (256,000 bits per second).

On the Switchboard half of Hub5'00, the best of three professional transcribers scored 5.1% WER. The cheapest single model at that level without an external language model is Tüske et al.'s 2000-hour conformer encoder with an LSTM decoder, at 4.8% WER and an estimated 6.8e9 FLOP/s, reading 8,000 log-mel values per second from 8 kHz telephone audio. Its decoder term is a lower bound (one BPE token per word).

On the CallHome half no row reaches the IBM transcribers' 6.8%. The best, Tüske et al.'s conformer-conformer model, scores 7.6%. Against Microsoft's measurement of 11.3% for a commercial two-pass transcription, Tüske's model 8 (8.0%, 6.8e9 FLOP/s) is above, and NVIDIA's Conformer-CTC large matches it (11.3% under Whisper's normaliser, 8.7e9 FLOP/s).

On the 12-word keyword task of Speech Commands v2, the person's level is the author's own self test, described under "Human comparisons": 97.5%. The cheapest network above it is BC-ResNet-1.5, at 97.6% and a counted 1.0e7 FLOP per second of audio on 4,040 input values per second. The next network down, BC-ResNet-1, scores 96.9% at 5.7e6 FLOP/s. No other keyword, wake-word, or Morse task has a measured human level.

## How compute was counted

`count_speech.py` builds each network without weights and counts it with fvcore. Its output is `count_output.json` and `count_log.txt`. FLOP = 2 x MAC throughout.

The clock is the recording's own. For LibriSpeech, `librispeech_stats.py` read the 5,559 utterance durations from the FLAC headers of the openslr tarballs (test-clean is 5.403 h and test-other 5.342 h), and the transcripts. Attention cost grows with the square of utterance length, so each attention model was counted at three lengths, fitted as a + bT + cT^2, and summed over the real durations. `flop_per_pass` is the mean per utterance and `passes_per_second` is utterances per second of audio.

Whisper's encoder has 1,500 fixed positions, so every utterance is padded to a 30 s window (`max_source_positions` in the released config). As evaluated, the encoder runs once per utterance on 30 s, which is most of Whisper's cost on short utterances: Whisper tiny.en spends 2.7e9 MAC/s on the encoder and 1.1e8 on the decoder on test-clean. The decoder is counted per token by formula with a key-value cache; the formula matches fvcore on a 20-token pass within 0.03% for every size. Token counts come from tokenizing the lowercased references with Whisper's own tokenizer (3.0 tokens/s); Whisper's real output is cased and punctuated, so this is an estimate.

For Switchboard and CallHome, per-segment durations are not public, so the encoders were evaluated at the mean segment length: 2.1 h over 1,831 segments (4.13 s) and 1.6 h over 2,628 (2.19 s), from Saon et al. Table 4 and the segment counts in Kaldi's swbd results file. Those rows are marked estimated. CallHome's short segments make Whisper's padded encoder twice as costly per second there as on Switchboard.

Transducer and attention decoders are counted per emitted token, times the beam where the score used one. The Conformer transducers of Gulati et al. are counted with greedy search (the paper does not state a beam). Tüske et al.'s decoders use beam 16 (Sec. 3), estimated as one MAC per decoder parameter per token per hypothesis.

Counts against published figures:

| Network | Counted | Published |
|---|---|---|
| QuartzNet 15x5, 30 s, GFLOP | 56.5 | 55.7 (Kim et al. 2022 Table 3) |
| Citrinet-256 / 512 / 1024, 30 s, GFLOP | 16.3 / 62.3 / 244.4 | 16.8 / 63.1 / 246.3 |
| Conformer-CTC-S / M / L, 30 s, GFLOP | 29.3 / 77.9 / 298.1 | 26.2 / 71.7 / 280.6 |
| Hello Edge DNN-S / DS-CNN S / M / L, ops per clip | 158K / 5.33M / 19.3M / 56.1M | 159K / 5.4M / 19.8M / 56.9M |
| BC-ResNet-1 / 8, multiplies per clip | 2.86M / 88.9M | 3.1M / 89.1M |
| Citrinet-256 / 512 / 1024 parameters | 9.7M / 36.4M / 142.1M | 9.8M / 36.5M / 142M |
| Conformer S / M / L transducer parameters | 10.3M / 32.4M / 120.3M | 10.3M / 30.7M / 118.8M |

The QuartzNet and Citrinet matches show that the Squeezeformer paper's "GFLOPs" are FLOP = 2 x MAC, so its Squeezeformer figures are used as printed. The Conformer-CTC counts run 6 to 12% above the paper's. The gap is probably in the relative-position attention, which is counted in full (a projection of 2T-1 position embeddings and a T x 2T-1 score matrix per layer), and in the subsampling block, which the paper does not specify. Hello Edge's "Ops" count multiplications and additions, and halving them gives the counted MACs.

## Human comparisons

LibriSpeech: Amodei et al. (2015, Sec. 6.1, Table 13) paid Amazon Mechanical Turk workers, mostly in the US, to transcribe each test set. Two workers did each clip of typically about 5 s, they could replay freely, and the better of the two transcriptions was scored. They spent about 27 s per transcription. Results were 5.83% on LibriSpeech test-clean and 12.69% on test-other. Many scores in the rows come from the Whisper paper, which scores with its own lenient text normaliser; the human figure used standard scoring.

Switchboard and CallHome: Saon et al. (2017, Sec. 2, Table 1) had Appen's three professional transcribers, native US English speakers familiar with the LDC guidelines, transcribe Hub5'00 independently, each checked by a fourth senior transcriber. After checking they scored 5.6, 5.1 and 5.2% on Switchboard and 7.8, 6.8 and 7.6% on CallHome. The first pass took 12 to 14 times real time and the check 1.7 to 2 times. Xiong et al. (2016, Sec. 2) sent the same test set through a commercial vendor's routine two-pass transcription and measured 5.9% and 11.3%. Tüske et al. note that 36 of the 40 Switchboard test speakers appear in the training data, which flatters the machines on that half.

Speech Commands v2, 12 classes: no published measurement of people on this test set was found, so the author tested himself. The test drew 120 clips at random from the benchmark's own test set, 10 from each of the 12 answer categories, with a fixed seed. Each clip played once, and replays were allowed and used on 5 clips. He scored 117 of 120, 97.5%, with a 95% binomial interval of 92.9 to 99.5, at a median of 1.7 seconds from the clip starting to the answer. The summary of the result is in `keyword-self-test/results-summary.json`. The level is applied only to rows on this test set, not to version 1 of the benchmark, which has different clips.

## Choices that set the rows

- A recognizer is in this table only where its own network produces the text. Scores obtained with a separate language model or a decoding graph are not used; where a paper also gives a score without one, that score is the row.
- `performance_vs_human` for word error rate is `match` within 10% (relative) of the human rate, `above` if more than 10% better, and `below` if more than 10% worse. For the keyword task it compares the scores directly.
- Switchboard and CallHome human level: the best of the three quality-checked IBM/Appen transcribers (5.1 and 6.8), the stricter of the two measurements. Microsoft's 5.9 and 11.3 are in `human_source`.
- Whisper is counted as evaluated, with the encoder on a padded 30 s window for every utterance, and greedy decoding (Table 8). One beam-5 row (tiny.en) is added because beam search moves it to the human level on test-other; temperature-fallback re-decodes are not counted.
- Whisper on Switchboard and CallHome is assumed to run on the standard NIST segments (the paper does not say), and its token rate is taken as words per second times LibriSpeech's tokens-per-word ratio.
- Squeezeformer rows use the published 30 s figure divided by 30, not a count.
- Details the sources do not state, and the value used: the Conformer subsampling block (two 3x3 stride-2 conv2d), the Gulati transducer vocabulary (1,024) and search (greedy), NeMo Conformer-CTC large's vocabulary (1,024), the Squeezeformer feature size (80 log-mel), the Hey Snips sample rate (16 kHz), and the Morse sample bits (16). Rows depending on these are marked estimated where it matters for input, and the choice is written in `compute_basis`.
- Tüske et al.: the rebuilt 2000-hour encoder has 101M parameters against 99M published for encoder and decoder together, so its count is a little high; the decoder is sized as published total minus rebuilt encoder, using the 300-hour decoder for model 8. One BPE token per word is a lower bound.
- The Hub5'00 sample format is taken from Kaldi's recipe (8 kHz, converted to 16-bit PCM by sph2pipe).
- Hello Edge used its own 80:10:10 split of Speech Commands v1, so it is a separate task from the standard test list used by BC-ResNet.
- The Morse row is a hobbyist blog result on synthetic clips. It is the only Morse decoder found with a published architecture and a score.
- Speech Commands, Hey Snips and Morse rows count one pass per clip (or per 10 ms frame for streaming Hey Snips), as evaluated.
