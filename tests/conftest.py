import io
import math
import struct
import wave
from pathlib import Path

import pytest

from comun.storage import Storage, Vault

PASSPHRASE = "una clave larga"
TONES = {"a": 300, "b": 700, "c": 1300}


def speech(text: str, rate: int = 16000) -> bytes:
    """Stand-in speech: one tone per letter, with a short gap between letters."""
    frames = []
    for letter in text:
        frames += [int(9000 * math.sin(2 * math.pi * TONES[letter] * i / rate)) for i in range(int(0.12 * rate))]
        frames += [0] * int(0.04 * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", f) for f in frames))
    return buf.getvalue()


WORDS = ["abc", "cab", "bca", "acb", "bac", "cba", "aab", "bbc", "cca", "abab", "caca", "bcbc", "aacc", "bbaa"]


def charter_text(training: bool = True, encrypt: bool = True, words=()) -> str:
    text = (Path(__file__).parent / "charter.md").read_text(encoding="utf-8")   # Sala's example charter
    text = text.replace("training: false", f"training: {str(training).lower()}")
    if words:
        text = text.replace("words: []", "words:\n" + "".join(f"  - {w}\n" for w in words))
    return text.replace("  encrypt: false", f"  encrypt: {str(encrypt).lower()}")


@pytest.fixture
def make_drive(tmp_path):
    def make(training=True, encrypt=True, consent_every=1, words=WORDS, group_words=()) -> Path:
        root = tmp_path / "data"
        vault = Vault.create(root, PASSPHRASE) if encrypt else None
        store = Storage(root, vault)
        (root / "charter.md").write_text(charter_text(training, encrypt, group_words), encoding="utf-8")
        for i, word in enumerate(words):
            store.save_sample("es", speech(word), word, encrypt, train=(i % consent_every == 0))
        return root
    return make
