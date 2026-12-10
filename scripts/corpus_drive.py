"""Build a Sala data folder from Meta's Omnilingual corpus, for testing Aprende with the real model.

    python scripts/corpus_drive.py jmx_Latn /tmp/drive --count 40 --split train

Every clip is saved as a sample with training consent, encrypted with COMUN_PASSPHRASE. The
corpus is public (facebook/omnilingual-asr-corpus, CC-BY-4.0); no community recording is used.
Note the base models were trained on the corpus's train split, so this tests that the pipeline
works, not how much a group's own recordings would help.
"""
import argparse
import os
import subprocess
from pathlib import Path

from datasets import Audio, load_dataset

from comun.storage import Storage, Vault


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("language")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-seconds", type=float, default=20)
    ap.add_argument("--charter", type=Path, required=True, help="a charter with samples and training on")
    args = ap.parse_args()

    ds = load_dataset("facebook/omnilingual-asr-corpus", args.language, split=args.split)
    ds = ds.cast_column("audio", Audio(decode=False))
    length = next(c for c in ds.column_names if "duration" in c.lower())
    ds = ds.filter(lambda row: row[length] <= args.max_seconds)
    vault = Vault.create(args.folder, os.environ["COMUN_PASSPHRASE"])
    store = Storage(args.folder, vault)
    (args.folder / "charter.md").write_text(args.charter.read_text(encoding="utf-8"), encoding="utf-8")
    n = min(args.count, len(ds))
    for row in ds.select(range(n)):
        wav = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1",
                              "-f", "wav", "pipe:1"], input=row["audio"]["bytes"], capture_output=True,
                             check=True).stdout
        store.save_sample(args.language, wav, row["raw_text"].strip(), encrypt=True, train=True)
    print(f"{args.language}: {n} samples in {args.folder}")


if __name__ == "__main__":
    main()
