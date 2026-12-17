"""Bring recordings made in Serambi's Teach tab (Enseña Común) onto a Sala drive, so Aprende can train on them.

Serambi exports two kinds of file: a Teach export (corrections, each with the speaker's recording) and a scene
export (a scene a speaker told, one recording per line). Each recording becomes a Sala sample with the text the
speaker confirmed. Consent carries over as the speaker gave it in Serambi:

  - "tool testing" or "training" consent  ->  the sample can test models
  - "training" consent                     ->  the sample can also train one
  - neither, or no consent recorded        ->  skipped, and reported

Accepted lines with no recording, and recordings with no confirmed text, are skipped too.
"""
from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from comun.storage import Storage


@dataclass
class Item:
    audio: bytes
    mime: str
    text: str
    train: bool


@dataclass
class Result:
    saved: int = 0
    training: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, why: str) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + 1


def _consent(speaker: dict | None) -> tuple[bool, bool]:
    c = (speaker or {}).get("consent") or {}
    train = bool(c.get("train"))
    return (train or bool(c.get("improve"))), train


def items(export: dict, result: Result) -> list[Item]:
    audio = export.get("audio") or {}
    out: list[Item] = []
    if export.get("kind") == "teach-export":
        speakers = {s["id"]: s for s in export.get("speakers", [])}
        for r in export.get("records", []):
            text = (r.get("correction_text") or "").strip()
            if not r.get("correction_audio"):
                result.skip("no recording"); continue
            if not text:
                result.skip("no confirmed text"); continue
            ok, train = _consent(speakers.get(r.get("speaker_id")))
            if not ok:
                result.skip("no consent to use"); continue
            a = audio.get(r["correction_audio"])
            if not a:
                result.skip("recording missing from file"); continue
            out.append(Item(base64.b64decode(a["b64"]), a.get("mime", ""), text, train))
    elif export.get("kind") == "scene-export":
        scene = export.get("scene") or {}
        ok, train = _consent(export.get("speaker"))
        if not scene.get("checked"):
            result.skip("scene not confirmed by the speaker")
            return out
        for t in scene.get("turns", []):
            text = (t.get("text") or "").strip()
            if not t.get("audio"):
                result.skip("no recording"); continue
            if not text:
                result.skip("no confirmed text"); continue
            if not ok:
                result.skip("no consent to use"); continue
            a = audio.get(t["audio"])
            if not a:
                result.skip("recording missing from file"); continue
            out.append(Item(base64.b64decode(a["b64"]), a.get("mime", ""), text, train))
    else:
        raise ValueError("Not a Serambi Teach export or scene export.")
    return out


def to_wav(audio: bytes) -> bytes:
    """Browser recordings are WebM or MP4; Aprende reads 16 kHz mono WAV."""
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
                          input=audio, capture_output=True, check=True).stdout


def import_exports(files: list[Path], store: Storage, language: str, encrypt: bool = True) -> Result:
    result = Result()
    for f in files:
        export = json.loads(Path(f).read_text(encoding="utf-8"))
        for it in items(export, result):
            store.save_sample(language, to_wav(it.audio), it.text, encrypt=encrypt, train=it.train)
            result.saved += 1
            result.training += it.train
    return result
