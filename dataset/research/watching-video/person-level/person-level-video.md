# Person-level scores on the watching-video benchmarks

Four watching-video rows take their comparison with people from a study other than the system's own paper. This note derives those four figures. `person_level.csv` holds them with the figures measured in the rows' own sources.

| Benchmark | Metric | Person | Method | Who |
|---|---|---|---|---|
| Something-Something V1 | top-1 (%) | 60 | published study on this benchmark | 10 untrained people |
| LRS3 | WER (%) | 92.9 | published study on a close task | professional lipreaders |
| nvGesture, online | Levenshtein accuracy (%) | 88.4 | published study on a close task, converted | 6 subjects |
| UCF-Crime | frame AUC (%) | 92.5 | second labelling, converted | 3 annotators, merged |

## Something-Something V1

The dataset paper reports a person's accuracy on the full 174-class task. The ICCV version of [Goyal et al. (2017)](https://openaccess.thecvf.com/content_ICCV_2017/papers/Goyal_The_Something_Something_ICCV_2017_paper.pdf), Section 4.3 (page 5849), says the authors ran "an informal human evaluation on the complete dataset (174 classes) with 10 individuals who classified ∼ 700 test samples in total, achieving an accuracy of ∼ 60%". The sentence is not in arXiv v2 (1706.04261). The paper does not say who the ten people were, how the answer was given (picking one of 174 templates from a list, or otherwise), or whether they were trained.

The binomial sampling error alone on 700 clips at 60% is about 1.9 points, so 56 to 64 at two standard errors; the "∼" on both numbers adds an unknown rounding. The paper gives no range.

This is V1, the 108,499-video collection the TSM row is scored on. Something-Something V2 keeps the 174 templates (VideoMAE paper, arXiv 2203.12602, Sec. 4) with a larger and cleaner collection, so the V1 figure is not a measurement of people on V2, and the V2 rows carry no comparison.

## LRS3

LRS3 is TED and TEDx talks from YouTube. The closest published study is the professional lipreaders on LSVSR, which is also YouTube video ([Shillingford et al. 2018](https://arxiv.org/abs/1807.05162), Table 1): 92.9% WER without context on 274 clips of at least 6 words, and 86.4% with the first six words, the title, and the category given, on 153 clips. They saw the whole head, up to 10 replays, at half or normal speed. The other professional figure, 73.8% on BBC news (Chung et al. 2017, Table 5), is further from LRS3's material and is not used.

## nvGesture, online detection and classification

The same study gives the person's Levenshtein accuracy. Köpüklü et al. (arXiv 1901.10323, section "Real-Time Classification Results") score each of the 482 test videos separately, as one minus the edit distance between the predicted and true gesture sequences divided by the number of true gestures, and average over videos. Each nvGesture test video holds one gesture. A person who gives one label per video therefore scores 1 on a correct video and 0 on a wrong one, so their Levenshtein accuracy equals their classification accuracy, 88.4%. The conversion assumes the person makes no extra or missed detections, which holds for a labeller asked for one label per video. It differs from the network's task in two ways: the person names the gesture after the clip ends rather than during it, and sees colour video while the row's system uses depth.

## UCF-Crime

A second labelling of the whole test set exists. [Al-lahham et al. (2024)](https://arxiv.org/abs/2408.05191), Section 4.2, gave each of the 290 test videos to three independent annotators and merged their labels into UCF-R, released as `UCF-R-annotations.txt` in the paper's Google Drive folder. The original key is `Temporal_Anomaly_Annotation_for_Testing_Videos.txt` from the UCF-Crime release. `scripts/ucf_r_vs_ucf_crime.py` compares the two, and its output is in `scripts/ucf_r_vs_ucf_crime.out`. The benchmark metric is ROC AUC over all test frames pooled. A binary labelling used as a score has

$$
\text{AUC} = \tfrac{1}{2}\left(\text{TPR} + \text{TNR}\right),
$$

where TPR is the fraction of key-anomalous frames the labelling marks anomalous and TNR the fraction of key-normal frames it leaves normal. Over the 1,111,933 test frames the key marks 84,331 (7.58%, matching the paper's figure) and UCF-R marks 190,753 (17.16%; the paper says 16.55%, and the gap is probably whether interval ends are inclusive). Then

$$
\text{TPR} = \frac{80{,}713}{84{,}331} = 0.957, \qquad \text{TNR} = \frac{917{,}562}{1{,}027{,}602} = 0.893, \qquad \text{AUC} = \tfrac{1}{2}(0.957 + 0.893) = 92.5\%.
$$

Restricted to the 140 anomalous videos, the AUC is 83.3% (TNR 0.709). Three things qualify the 92.5. UCF-R is three people merged, not one. Its annotators were told to mark every anomalous frame, including the run-up and aftermath, which the original annotators often left unmarked, so most of the disagreement is a difference of instruction. A person giving graded scores rather than binary labels could score higher. The Sultani et al. row scores 75.4% on the same metric.
