"""Utterance durations, word counts and Whisper token counts for LibriSpeech
test-clean and test-other, read from the openslr tarballs (resources/12).

Durations come from each FLAC file's STREAMINFO block (sample rate and total
samples). Token counts tokenize the reference transcript, lowercased, with a
leading space, using Whisper's English-only (GPT-2) and multilingual tokenizers;
Whisper's real output is cased and punctuated, so these counts are estimates.

Usage: python -I librispeech_stats.py <dir holding test-clean.tar.gz and test-other.tar.gz>
Writes librispeech_stats.json beside this script.
"""
import json
import os
import sys
import tarfile

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = {
    "en": Tokenizer.from_file(os.path.join(HERE, "sources", "hf_configs", "openai_whisper-tiny.en.tokenizer.json")),
    "multi": Tokenizer.from_file(os.path.join(HERE, "sources", "hf_configs", "openai_whisper-large-v2.tokenizer.json")),
}


def flac_duration(b):
    assert b[:4] == b"fLaC"
    # first metadata block is STREAMINFO; its data starts at byte 8
    si = b[8:8 + 34]
    sr = (si[10] << 12) | (si[11] << 4) | (si[12] >> 4)
    total = ((si[13] & 0x0F) << 32) | (si[14] << 24) | (si[15] << 16) | (si[16] << 8) | si[17]
    return total / sr, sr


def main(d):
    out = {"whisper_tokens": {"en": {}, "multi": {}}}
    for split in ("test-clean", "test-other"):
        durs, texts, rates = {}, {}, set()
        with tarfile.open(os.path.join(d, f"{split}.tar.gz")) as tf:
            for m in tf:
                if m.name.endswith(".flac"):
                    head = tf.extractfile(m).read(64)
                    dur, sr = flac_duration(head)
                    rates.add(sr)
                    durs[os.path.basename(m.name)[:-5]] = dur
                elif m.name.endswith(".trans.txt"):
                    for line in tf.extractfile(m).read().decode().splitlines():
                        uid, txt = line.split(" ", 1)
                        texts[uid] = txt
        ids = sorted(durs)
        assert set(ids) == set(texts)
        D = [durs[i] for i in ids]
        words = sum(len(texts[i].split()) for i in ids)
        out[split] = {
            "utterances": len(ids), "seconds": sum(D), "hours": sum(D) / 3600,
            "mean_utt_s": sum(D) / len(D), "words": words, "words_per_s": words / sum(D),
            "sample_rates": sorted(rates), "durations": D,
        }
        for k, tok in TOK.items():
            toks = [len(tok.encode(" " + texts[i].lower(), add_special_tokens=False).ids) for i in ids]
            out["whisper_tokens"][k][split] = toks
            out[split][f"whisper_{k}_tokens_per_s"] = sum(toks) / sum(D)
        out[split]["wordpieces_per_s_est"] = out[split]["whisper_en_tokens_per_s"]
        print(split, {k: v for k, v in out[split].items() if k != "durations"})
    json.dump(out, open(os.path.join(HERE, "librispeech_stats.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1])
