"""Bring recordings made in Serambi (Enseña Común) onto a Sala drive, so Aprende can train on them.

Serambi exports three kinds of file: a Teach export (corrections, each with the speaker's recording), a scene
export (a scene a speaker told, one recording per line) and a language pack (a zip or folder with pack.json; see
docs/PACK-FORMAT.md in the Serambi repository). Each recording becomes a Sala sample with the text the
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
import zipfile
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


def pack_items(read, result: Result) -> list[Item]:
    """A language pack: `read(path)` returns the bytes of a file inside it. Each scene carries its speaker's consent."""
    try:
        pack = json.loads(read("pack.json"))
    except (KeyError, FileNotFoundError):
        raise ValueError("No pack.json: not a language pack.")
    if pack.get("format") != "comun-language-pack":
        raise ValueError("Not a language pack.")
    if int(pack.get("version", 1)) > 1:
        raise ValueError(f"This pack is version {pack['version']}; Aprende reads version 1.")
    out: list[Item] = []
    for path in pack.get("scenes", []):
        scene = json.loads(read(path))
        credit = scene.get("credit") or {}
        ok, train = _consent({"consent": credit.get("consent")})
        for t in scene.get("turns", []):
            text = (t.get("text") or "").strip()
            if not credit.get("checked"):
                result.skip("scene not confirmed by the speaker"); continue
            if not t.get("audio"):
                result.skip("no recording"); continue
            if not text:
                result.skip("no confirmed text"); continue
            if not ok:
                result.skip("no consent to use"); continue
            try:
                audio = read(t["audio"])
            except (KeyError, FileNotFoundError):
                result.skip("recording missing from file"); continue
            out.append(Item(audio, "", text, train))
    return out


def _pack_reader(path: Path):
    if path.is_dir():
        root = path.resolve()
        def read(name: str) -> bytes:
            target = (root / name).resolve()
            if root not in target.parents:
                raise FileNotFoundError(name)   # a path that leaves the pack
            return target.read_bytes()
        return read
    z = zipfile.ZipFile(path)
    return lambda name: z.read(name)


def to_wav(audio: bytes) -> bytes:
    """Browser recordings are WebM or MP4; Aprende reads 16 kHz mono WAV."""
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
                          input=audio, capture_output=True, check=True).stdout


def import_exports(files: list[Path], store: Storage, language: str, encrypt: bool = True) -> Result:
    result = Result()
    for f in files:
        f = Path(f)
        if f.is_dir() or f.suffix == ".zip":
            found = pack_items(_pack_reader(f), result)
        else:
            found = items(json.loads(f.read_text(encoding="utf-8")), result)
        for it in found:
            store.save_sample(language, to_wav(it.audio), it.text, encrypt=encrypt, train=it.train)
            result.saved += 1
            result.training += it.train
    return result
