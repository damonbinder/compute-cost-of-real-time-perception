"""Build explorer/index.html from dataset/points.csv.

Writes one self-contained static page with the whole dataset embedded. No
network, no libraries, no dependencies beyond the Python standard library.

    python3 explorer/build.py

Columns with few distinct values are dictionary-encoded so the page stays small;
free text is embedded as written.
"""

import base64
import csv
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "..", "dataset")
# Where a research note opens from the page: its page in the public repository, where the markdown is rendered.
BLOB = "https://github.com/damonbinder/compute-cost-of-real-time-perception/blob/main/dataset/"

KINDS = ["Games", "Driving and flying", "Robotics", "Video", "Primitives",
         "Speech to text", "Keywords and signals", "Voices", "Non-speech sounds"]
SENSE = {"sight": "Sight", "sound": "Sound"}
NUMERIC = ["cameras", "input_height", "input_width", "input_channels", "frames_fed_per_second",
           "frames_stacked_per_pass", "input_numbers_per_pass", "new_input_numbers_per_second",
           "input_bits_per_number", "flop_per_pass", "passes_per_second", "compute_flop_per_second",
           "vision_network_flop_per_pass", "parameters", "compute_precision_bits", "output_values_per_pass", "score",
           "audio_channels", "sample_rate_hz", "sample_bits", "features_per_frame", "raw_audio_bits_per_second"]
VS = {"below": "Below a person", "match": "Matches a person", "above": "Exceeds a person", "": "No human comparison"}

with open(os.path.join(DATASET, "points.csv"), newline="", encoding="utf-8") as f:
    points = list(csv.DictReader(f))
COLUMNS = list(points[0].keys())


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def year(r):
    m = re.match(r"(\d{4})", r["release_date"])
    return int(m.group(1)) if m else None


# The page's own names for a few columns, and the order it reads them in.
COLS = ["point_id", "task", "network", "benchmark", "kind", "sense", "frontier", "year", "research_note", "language_model",
        "notes_text"] + [c for c in COLUMNS if c not in ("point_id", "kind", "sense", "task", "system", "notes", "research_note",
                                                         "language_model")]
recs = []
for r in points:
    d = {c: (num(r[c]) if c in NUMERIC else r[c]) for c in COLUMNS}
    d.update(network=r["system"], benchmark="", frontier="yes", year=year(r), notes_text=r["notes"],
             sources=r["sources"].replace(" ; ", "; "))
    recs.append(d)


def text(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(int(v)) if v == int(v) and abs(v) < 1e15 else "%.6g" % v
    return str(v)


table = [[text(d.get(c)) for c in COLS] for d in recs]
enc, index = {}, {}
for j, c in enumerate(COLS):
    counts = Counter(row[j] for row in table)
    if len(counts) <= len(table) / 4:
        enc[c] = [v for v, _ in counts.most_common()]
        index[c] = {v: i for i, v in enumerate(enc[c])}
encoded = [[index[c][row[j]] if c in index else row[j] for j, c in enumerate(COLS)] for row in table]


def dimension(name, values, order, ramp=False):
    """One colour-and-filter dimension: its value labels and a per-row index."""
    keep = [v for v in order if v in set(values)]
    assert set(values) <= set(keep), (name, set(values) - set(keep))
    d = {"name": name, "values": keep, "idx": [keep.index(v) for v in values]}
    if ramp:
        d["ramp"] = True
    return d


def year_bucket(d):
    y = d.get("year")
    return "Not dated" if not y else "2015 or earlier" if y <= 2015 else "2016 to 2018" if y <= 2018 else \
        "2019 to 2020" if y <= 2020 else "2021 to 2022" if y <= 2022 else "2023 to 2024" if y <= 2024 else "2025 to 2026"


def compared(d):
    h = d["human_comparison"]
    return "Head to head" if "head to head" in h else "Separately, close task" if "close task" in h else \
        "Separately, same task" if "separately" in h else "Not measured"


FOUND = {"counted in code": "Counted in code", "published": "Published", "estimated": "Estimated"}
CLOCK = {"yes": "Live", "offline benchmark": "Offline benchmark"}
dims = [
    dimension("Kind of task", [d["kind"] for d in recs], KINDS),
    dimension("Sense", [SENSE[d["sense"]] for d in recs], ["Sight", "Sound"]),
    dimension("Built on a language model",
              ["Language model" if d["language_model"] == "yes" else "Purpose-built network" for d in recs],
              ["Purpose-built network", "Language model"]),
    dimension("Performance vs a person", [VS[d["performance_vs_human"]] for d in recs],
              ["Exceeds a person", "Matches a person", "Below a person", "No human comparison"]),
    dimension("How people were compared", [compared(d) for d in recs],
              ["Head to head", "Separately, same task", "Separately, close task", "Not measured"]),
    dimension("How compute was found", [FOUND[d["compute_kind"]] for d in recs],
              ["Counted in code", "Published", "Estimated"]),
    dimension("Clock", [CLOCK[d["runs_in_real_time"]] for d in recs], ["Live", "Offline benchmark"]),
    dimension("Year", [year_bucket(d) for d in recs],
              ["2015 or earlier", "2016 to 2018", "2019 to 2020", "2021 to 2022", "2023 to 2024", "2025 to 2026",
               "Not dated"], ramp=True),
]
# The legend for kinds of task is headed by sense: the first five kinds are sight, the rest sound.
dims[0]["heads"] = {"0": "Sight", str(KINDS.index("Speech to text")): "Sound"}
dims[0]["square"] = list(range(KINDS.index("Speech to text"), len(KINDS)))
dims[1]["square"] = [1]
LABELS = {"task": "Task", "network": "System"}
payload = {
    "cols": COLS, "enc": enc, "rows": encoded,
    "labels": [LABELS.get(c, c.replace("_", " ").capitalize()) for c in COLS],
    "enums": {"performance_vs_human": {"below": "Below a person", "match": "Matches a person",
                                       "above": "Exceeds a person"}},
    "wide": [], "dims": dims, "models": {}, "modelLabels": [], "release": [None] * len(recs),
    "range": [None] * len(recs), "timeRange": [None] * len(recs), "blob": BLOB,
}
with open(os.path.join(HERE, "template.html"), encoding="utf-8") as f:
    html = f.read()
html = html.replace("__DATA__", json.dumps(payload, separators=(",", ":")))

# The narrow-screen fallback. Below 768 px the page shows this static image instead of the live plot. It is embedded,
# not linked, so the page stays a single file.
with open(os.path.join(HERE, "fallback.webp"), "rb") as f:
    fallback = base64.b64encode(f.read()).decode("ascii")
html = html.replace("__FALLBACK__", "data:image/webp;base64," + fallback)
out = os.path.join(HERE, "index.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print("wrote %s (%.0f KB, %d points, %d encoded columns)" % (out, len(html) / 1024, len(points), len(enc)))
