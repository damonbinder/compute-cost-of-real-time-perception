"""Score the UCF-R re-annotation (three annotators per video, merged) against the
original UCF-Crime test key with the benchmark's metric, frame-level ROC AUC over
all test frames concatenated.

A binary labelling used as a score has AUC = (TPR + TNR) / 2, with ties counted 1/2.
Usage: python3 -I ucf_r_vs_ucf_crime.py <UCF-R-annotations.txt> <Temporal_Anomaly_Annotation_for_Testing_Videos.txt>
"""
import sys, re

r_path, o_path = sys.argv[1], sys.argv[2]

ucfr = {}
for line in open(r_path):
    line = line.strip()
    if not line:
        continue
    if '|' in line:
        name, n, iv = line.split('|')
        ivs = [int(x) for x in re.findall(r'-?\d+', iv)]
    else:
        name, n, iv = line.split()
        ivs = [int(iv)]
    ucfr[name] = (int(n), [] if ivs == [-1] else list(zip(ivs[0::2], ivs[1::2])))

orig = {}
for line in open(o_path):
    p = line.split()
    if not p:
        continue
    name = p[0].replace('.mp4', '')
    nums = [int(x) for x in p[2:6]]
    ivs = [(nums[0], nums[1])] if nums[0] != -1 else []
    if nums[2] != -1:
        ivs.append((nums[2], nums[3]))
    orig[name] = ivs

missing = sorted(set(orig) - set(ucfr))
print('videos in original key:', len(orig), ' in UCF-R:', len(ucfr), ' missing from UCF-R:', missing)

def mask(n, ivs):
    m = [0] * n
    for a, b in ivs:
        for i in range(max(a, 0), min(b, n - 1) + 1):
            m[i] = 1
    return m

TP = FN = TN = FP = 0
tot = 0
for name, (n, rivs) in ucfr.items():
    if name not in orig:
        continue
    k = mask(n, orig[name])
    r = mask(n, rivs)
    for a, b in zip(k, r):
        if a and b: TP += 1
        elif a: FN += 1
        elif b: FP += 1
        else: TN += 1
    tot += n
pos, neg = TP + FN, TN + FP
tpr, tnr = TP / pos, TN / neg
print('frames:', tot, ' key-anomalous:', pos, f'({100*pos/tot:.2f}%)', ' UCF-R-anomalous:', TP + FP, f'({100*(TP+FP)/tot:.2f}%)')
print(f'TPR (key-anomalous frames UCF-R also marks) = {TP}/{pos} = {tpr:.4f}')
print(f'TNR (key-normal frames UCF-R also leaves normal) = {TN}/{neg} = {tnr:.4f}')
print(f'AUC of UCF-R labels against the original key = (TPR+TNR)/2 = {100*(tpr+tnr)/2:.2f}%')

# Same, restricted to the 140 anomalous videos only (the metric some papers also report)
TP = FN = TN = FP = 0
for name, (n, rivs) in ucfr.items():
    if name not in orig or not orig[name]:
        continue
    k = mask(n, orig[name]); r = mask(n, rivs)
    for a, b in zip(k, r):
        if a and b: TP += 1
        elif a: FN += 1
        elif b: FP += 1
        else: TN += 1
print(f'anomalous videos only: TPR={TP/(TP+FN):.4f} TNR={TN/(TN+FP):.4f} AUC={100*(TP/(TP+FN)+TN/(TN+FP))/2:.2f}%')
