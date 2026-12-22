# Column definitions

This file defines every column of `points.csv`. If other documentation conflicts with it, follow this file.

One row is one system doing one task from a stream of pixels or from sound. Numeric cells hold one bare number. A blank cell means the value is not published or does not apply; nothing is filled in by guess. The image columns are blank on sound rows and the audio columns are blank on sight rows. Anything estimated is marked as estimated in its `_kind` column, with the arithmetic in the matching `_basis` column.

FLOP are counted as two per multiply-accumulate: one multiplication and one addition for each weight applied. Normalization, activations, pooling, and element-wise operations are not counted. The count does not depend on the precision the arithmetic runs at.

| Column | Description | Allowed values and meanings |
|---|---|---|
| `point_id` | Unique identifier for the row, built from the system and the task. | N/A |
| `sense` | Whether the system works from pixels or from sound. | `sight` or `sound` |
| `kind` | The kind of task. A system built on a language model keeps the kind of its task. | `Games`: playing a video game from the screen.<br>`Driving and flying`: steering a car, drone, or walking robot from its cameras.<br>`Robotics`: moving objects with a robot arm or hand.<br>`Video`: answering a question about a video clip, such as naming the action or reading lips.<br>`Primitives`: tracking, depth, optical flow, and other quantities computed on the way to a task.<br>`Speech to text`: transcribing speech.<br>`Keywords and signals`: spotting a spoken keyword or wake word, or decoding Morse code.<br>`Voices`: judging who is speaking, which language, which emotion, or whether the speech is real or synthetic.<br>`Non-speech sounds`: everyday sounds, animal sounds, body sounds, and music.<br>The first five are sight and the last four are sound. |
| `task` | Short task name, including the benchmark where there is one. | N/A |
| `task_description` | One sentence on what the task is. | N/A |
| `system` | The system doing the task, with its variant where a paper reports several. | N/A |
| `organization` | Who built the system. | N/A |
| `release_date` | Month of the paper or release. | `YYYY-MM` |
| `sources` | The papers, code, and data the row was taken from. | URLs separated by ` ; ` |
| `input_source` | Where the pixels or the sound come from. | `camera`: cameras on a vehicle or robot, real or simulated.<br>`screen`: the rendered view of a game or driving simulator.<br>`video file`: recorded clips from a benchmark.<br>`recording`: recorded audio from a benchmark. |
| `cameras` | Number of cameras or views fed to the system at once. | Positive integer |
| `input_height` | Height in pixels of one frame as the network receives it, after any resizing or cropping. | Positive integer |
| `input_width` | Width in pixels of one frame as the network receives it. | Positive integer |
| `input_channels` | Channels per pixel as the network receives it: 3 for color, 1 for gray or depth. | Positive integer |
| `audio_channels` | Channels of audio as the system receives it. | Positive integer |
| `sample_rate_hz` | Samples per second of the audio as the system receives it, after any resampling. | Positive number |
| `sample_bits` | Bits per audio sample. | Positive integer |
| `front_end` | The first step applied to the audio, such as an 80-bin log-mel spectrogram with a 10 ms hop, or learned convolutions on the waveform. | N/A |
| `front_end_learned` | Whether that first step has learned weights. | `yes` or `no` |
| `features_per_frame` | Values per frame that a first step with no learned weights hands to the network. | Positive number. Blank for a learned first step. |
| `raw_audio_bits_per_second` | Sample rate × sample bits × channels of the audio as the system receives it. | Positive number |
| `frames_fed_per_second` | For sight, new frames per camera the system is fed in each second of the task's own clock, after any frame skipping. For sound, frames per second of audio from a first step with no learned weights. | Positive number. Blank where the task has no clock, and for a learned first step on sound. |
| `frames_stacked_per_pass` | How many frames per camera one pass of the network sees, counting past frames that are fed again. | Positive number |
| `input_numbers_per_pass` | Every value fed in one pass, including stacked past frames. | Positive number |
| `new_input_numbers_per_second` | Values fed per second with each value counted once. For sight, pixel values: new frames per second times the numbers in a frame, summed over cameras. For sound, spectrogram or other feature values per second of audio, or audio samples per second where the first step is learned. A first step with no learned weights (resizing, turning gray, pooling, a spectrogram) is treated as mechanical and the input is counted after it. A learned first layer is part of the network and the input is counted before it. Where a mechanical first step produces more bits than the audio it is computed from, the input is the audio samples. | Positive number. Blank where the task has no clock. |
| `input_bits_per_number` | Storage precision of one input value. A depth image counts 16 bits, the format depth cameras write. Audio samples and the feature values computed from them count 16 bits. | `8` or `16` |
| `input_kind` | Whether the input shape and rate are stated by the source or worked out. | `sourced`: read from the paper or the released code.<br>`estimated`: worked out from a partial description, with the reasoning in `input_basis`. |
| `input_basis` | Where the input figures come from, with the location in the source and any arithmetic. | N/A |
| `other_inputs` | Inputs besides pixels or sound, such as inertial sensors, joint angles, or a text command, with their size. They are not added to the pixel count. | N/A |
| `flop_per_pass` | FLOP for one pass of the whole system. | Positive number |
| `passes_per_second` | How often the system runs per second of the task's own clock. For a benchmark scored offline on video clips or audio recordings, the clock is the recording's. | Positive number. Blank where the task has no clock. |
| `compute_flop_per_second` | Everything the system runs to do the task, in FLOP per second of the task's own clock. Where several networks run at different rates this is their sum. No split into a vision share is made. Classical processing around the network is included where the source lets it be estimated. The arithmetic of a mechanical first step, such as computing a spectrogram, is not included. A decoder that writes its output one token at a time is counted once per token, times the beam width where the score used a beam. | Positive number. Blank where the task has no clock. |
| `compute_kind` | How the compute figure was found. | `counted in code`: the network was rebuilt without weights and its multiply-accumulates counted on an input of the shape the system is fed.<br>`published`: the source's own figure.<br>`estimated`: worked out from the paper's description, with the arithmetic in `compute_basis`. |
| `compute_as_published` | The compute figure as the source gives it, in the source's own unit. | N/A |
| `compute_basis` | How the compute figure was reached: each network's architecture, count, and rate, and the counting script and entry where one was used. Scripts are in the row's folder under `research/`. | N/A |
| `vision_network_flop_per_pass` | FLOP per pass of the vision network alone, recorded only where the architecture hands a small vector from a vision network to a separate module. | Positive number or blank |
| `non_network_compute` | What runs besides the networks (a state filter, a controller, a search) and whether it is in the total. | N/A |
| `parameters` | Number of weights in the system. | Positive number or blank |
| `compute_precision_bits` | Precision of the arithmetic when deployed or evaluated. | `64`, `32`, `16`, `8`, or blank if not disclosed |
| `hardware` | What the system runs on when deployed or evaluated. | N/A |
| `runs_in_real_time` | Whether the system was run on a live stream. | `yes`: deployed on a live stream, where it has to keep up with the world.<br>`offline benchmark`: scored on recorded clips or recordings, or in a simulator or game that waits for it. |
| `output_description` | What the system produces on each pass. | N/A |
| `output_values_per_pass` | How many numbers the system produces on each pass. | Positive number or blank |
| `score` | The system's result, where it is one number. | Number or blank |
| `score_metric` | What `score` measures, with its unit. | N/A |
| `score_text` | The result in words, including results that are not one number. | N/A |
| `evaluation` | The conditions the score was measured under. | N/A |
| `human_comparison` | Whether anyone measured people on the task. | `measured head to head`: people and the system were compared in the same study.<br>`measured separately on the same task`: a person's score on the same task and measure comes from another study.<br>`measured separately on a close task`: the nearest measured task differs from the system's in a way `human_baseline` describes.<br>`not measured`: no measurement of people was found. |
| `performance_vs_human` | How the system's result compares with the measured people. | `above`, `match`, `below`, or blank where people were not measured or the measurement does not support a label |
| `human_baseline` | The people's result and who they were. | N/A |
| `human_source` | Where the people's result comes from. | N/A |
| `notes` | Anything else needed to read the row. | N/A |
| `language_model` | Whether the system is built on a language model. | `yes` or `no` |
| `research_note` | Path, inside this folder, of the note that derives the row. | N/A |
