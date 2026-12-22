# Compute cost of real-time perception: dataset

Each row is one system doing one task from a stream of pixels (a camera feed, a game screen, or a video) or from sound. The row records how many numbers the system reads each second, how much compute it spends each second, and, where someone measured it, how its result compares with a person's.

The dataset was built with the assistance of Claude.

## The files

| File | What it holds |
|---|---|
| `points.csv` | 360 rows, 54 columns. One row is one task × one system. 168 tasks and 246 systems. 195 rows are sight and 165 are sound. |
| `COLUMNS.md` | The definition of every column and its allowed values. |
| `research/` | One folder per collection, each with a note deriving its rows and the scripts that counted the networks' operations. The papers, code, and model files the rows were taken from are not shipped here. Each row's `sources` column links to them. |

## How to read a row

Two numbers carry the comparison, and both are per second of the task's own clock:

- `new_input_numbers_per_second` is the values the system is fed, counting each value once. For sight these are pixel values as the network receives them after any resizing, cropping, or frame skipping. For sound they are the values of the spectrogram the network is fed, or the audio samples where the network's first layer is learned.
- `compute_flop_per_second` is everything the system runs to do the task, counted as two FLOP for each weight applied.

Dividing the second by twice the first gives the number of weights applied to each input number, which runs from about one to more than a million across the table.

`sense` says whether a row works from pixels (`sight`) or from sound (`sound`). `kind` sorts the sight rows into Games (18), Driving and flying (28), Robotics (68), Video (38), and Primitives (43), and the sound rows into Speech to text (72), Keywords and signals (21), Voices (38), and Non-speech sounds (34). Primitives are quantities computed on the way to a task, such as tracking, depth, and optical flow. `language_model` is `yes` on the 21 rows whose system is built on a language model.

`compute_kind` says how the compute figure was found. In 254 rows the system was rebuilt in code without weights and its operations counted, in 40 the figure is the source's own, and in 66 it is estimated from the paper's description. `input_kind` says the same for the input.

`runs_in_real_time` separates the 89 rows deployed on a live stream from the 271 scored on recordings or in a simulator that waits for the system. Every sound row is scored on recordings. For a recording the clock is its own: the compute for the clip as evaluated, divided by the clip's duration. Seven navigation rows are simulated agents whose task has no clock. They carry `flop_per_pass` but no per-second figures.

## Comparison with people

A comparison with a person is recorded only where someone measured it. 176 rows carry one: 99 `above`, 12 `match`, and 65 `below`. `human_comparison` says whether people and the system were compared in the same study or measured separately, and `human_baseline` and `human_source` give the people's result and where it comes from. Rows with no measurement are kept and left unlabeled. No human level is guessed.

## What is in and what is out

A system is in where pixels or sound go into a network and an action or an answer comes out, and processing them is most of the compute. Systems where search or planning ahead is most of the compute are out, as are systems where something other than the network does a large share of the work, such as a speech recognizer whose output is rescored by a separate language model. A few sound rows are classical systems with no network, such as Gaussian mixture models on spectral features, counted the same way. Computer-use agents working from occasional screenshots are out, because they are not on a live stream. Rows do not need to reach a person's level.

Rows are not independent. One system often appears on several tasks, and one task under several systems.

## Provenance

Every value comes from a paper, code, or data that was opened, and the `_basis` columns say where in the source. Each row's `research_note` is the path of the note in `research/` that derives it. Where a `compute_basis` cell names a counting script and an entry, the script is in the same folder as that note.
