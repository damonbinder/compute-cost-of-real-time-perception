# Compute cost of real-time perception

How much compute does a neural network spend to do a task from a stream of pixels or from sound, and how many numbers does it read each second while doing it? This repository holds a dataset of systems that drive, fly, play games, move objects, watch video, transcribe speech, and recognize voices and other sounds, and the explorer that plots it.

The dataset and the explorer were created with the assistance of Claude.

## What is here

| Path | What it holds |
|---|---|
| `dataset/` | 360 rows over 168 tasks, the column definitions, and a derivation note per collection with the scripts that counted the networks' operations. Start at [`dataset/README.md`](dataset/README.md). |
| `explorer/` | The scatter plot as a single self-contained HTML page, and the script that builds it from the table. |

## The explorer

`explorer/index.html` needs no server, no network, and no libraries. Open it in a browser. Everything it plots is embedded in the file.

To rebuild it after editing the table:

```
python3 explorer/build.py
```

That reads `dataset/points.csv`, substitutes it into `explorer/template.html`, and writes `explorer/index.html`. It uses nothing beyond the Python standard library.

## License

[CC0 1.0 Universal](LICENSE): the compilation, the derived estimates, the notes, and the explorer code are placed in the public domain. Copy, change, and redistribute any of it, with or without attribution.

The cited sources are a different matter. This dataset is derived from published papers, code, and benchmark results that remain under their own terms, and nothing here can waive rights in them. The waiver covers this repository's own content.
