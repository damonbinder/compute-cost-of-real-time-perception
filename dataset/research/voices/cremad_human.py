"""Human voice-only emotion recognition on CREMA-D, from the released ratings.

Reads sources/cremad/finishedResponses.csv (CREMA-D repository; one row per
final response, practice and repeated responses removed). queryType 1 is
voice only. A response is correct when respEmo equals dispEmo (the emotion
the actor was asked to portray). Also reports the response time ttr (ms):
per the repository README, "the response time in milliseconds".
Run: python3 cremad_human.py
"""
import csv
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "sources", "cremad", "finishedResponses.csv"))))
for qt, name in (("1", "voice only"), ("2", "face only"), ("3", "audio-visual")):
    r = [x for x in rows if x["queryType"] == qt]
    ok = sum(x["respEmo"] == x["dispEmo"] for x in r)
    ttr = [float(x["ttr"]) / 1000 for x in r if x["ttr"] not in ("", "NA")]
    raters = len({x["localid"] for x in r})
    clips = len({x["clipName"] for x in r})
    print(f"{name:13s} responses {len(r):6d}  raters {raters:5d}  clips {clips:5d}  "
          f"accuracy vs intended {ok/len(r):.4f}  ttr median {statistics.median(ttr):.2f} s  "
          f"mean {statistics.mean(ttr):.2f} s")
