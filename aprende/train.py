"""Fine-tune a speech model on a group's samples, scoring it on held-out samples before and after."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import random
import re
import time
from collections import Counter
from importlib.metadata import PackageNotFoundError, version

import torch

from comun.charter import words_in
from comun.langtest import cer

from . import __version__
from .drive import Drive, DriveError, Sample, say_words
from .model import RATE, fingerprint, waveform

HELD_OUT = 0.2
SCORED = re.compile(r"[\w']")   # what Sala's score compares: letters, digits, apostrophes


def split(samples: list[Sample], keep_out: set[str] = frozenset()) -> tuple[list[Sample], list[Sample]]:
    """(train, held_out). About one sample in five is held out, picked by a hash of its id, and so is
    any sample an earlier model was scored on (`keep_out`), so the held-out set only grows and scores
    stay comparable across nights. Small sets hold out at least two. Only samples whose speaker
    agreed to testing are held out."""
    def h(s: Sample) -> int:
        return int(hashlib.sha256(s.id.encode()).hexdigest()[:8], 16)

    scorable = [s for s in samples if "test" in s.uses]
    held = [s for s in scorable if h(s) % round(1 / HELD_OUT) == 0 or s.id in keep_out]
    if len(held) < 2:
        ids = {s.id for s in held}
        held += sorted((s for s in scorable if s.id not in ids), key=h)[: 2 - len(held)]
    ids = {s.id for s in held}
    return sorted((s for s in samples if s.id not in ids), key=lambda s: s.id), sorted(held, key=lambda s: s.id)


def score(model, samples: list[Sample], waves: dict[str, torch.Tensor], words=(), batch: int = 4) -> dict:
    """Letters wrong, with and without accents and tone marks, and how often the group's own words
    (the charter's word list: names, places, terms) were heard right."""
    model.eval()
    rows, errors, letters, errors_plain, letters_plain = [], 0, 0, 0, 0
    said, heard_right, missed = 0, 0, set()
    for i in range(0, len(samples), batch):
        part = samples[i: i + batch]
        for s, heard in zip(part, model.transcribe([waves[s.id] for s in part])):
            e, n = cer(s.text, heard)
            e2, n2 = cer(s.text, heard, marks=False)
            errors, letters, errors_plain, letters_plain = errors + e, letters + n, errors_plain + e2, letters_plain + n2
            rows.append({"id": s.id, "said": s.text, "heard": heard, "cer": round(100 * e / n, 1)})
            got = words_in(words, heard)
            for w in words_in(words, s.text):
                said += 1
                if w in got:
                    heard_right += 1
                else:
                    missed.add(w.term)
    out = {"cer": round(100 * errors / max(letters, 1), 1),
           "cer_plain": round(100 * errors_plain / max(letters_plain, 1), 1), "samples": rows}
    if said:
        out["words"] = {"said": said, "heard": heard_right, "missed": sorted(missed)}
    return out


def versions() -> dict[str, str]:
    out = {}
    for package in ("torch", "fairseq2", "omnilingual-asr", "comun"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            pass
    return out


def batches(samples: list[Sample], waves: dict[str, torch.Tensor], max_seconds: float) -> list[list[Sample]]:
    """Group samples of similar length so a batch holds at most `max_seconds` of audio."""
    out, current, size = [], [], 0
    for s in sorted(samples, key=lambda s: len(waves[s.id])):
        n = len(waves[s.id])
        if current and size + n > max_seconds * RATE:
            out.append(current)
            current, size = [], 0
        current.append(s)
        size += n
    if current:
        out.append(current)
    return out


def fit(model, samples, waves, *, epochs: int, lr: float, top_layers: int | None, max_seconds: float = 60,
        deadline: float | None = None, log=print, device: str = "cpu") -> dict:
    params = model.train_only(top_layers)
    groups = batches(samples, waves, max_seconds)
    total = epochs * len(groups)
    warmup = max(1, total // 10)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min((step + 1) / warmup, max(0.0, (total - step) / max(1, total - warmup))))
    rng = random.Random(0)
    history, steps, stopped = [], 0, False
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(groups)
        losses = []
        for group in groups:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                loss, tokens = model.loss([waves[s.id] for s in group], [s.text for s in group])
            (loss / max(tokens, 1)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item() / max(tokens, 1))
            steps += 1
            if deadline and time.monotonic() > deadline:
                stopped = True
                break
        history.append(round(sum(losses) / len(losses), 4))
        log(f"  epoch {epoch}/{epochs}: loss {history[-1]}")
        if stopped:
            log("  Out of time; stopping here. / Se acabó el tiempo.")
            break
    return {"epochs": len(history), "steps": steps, "loss": history, "stopped_early": stopped}


def train(drive: Drive, language: str, model, *, epochs: int = 10, lr: float = 2e-5, top_layers: int | None = 8,
          hours: float | None = None, min_samples: int = 10, max_seconds: float = 60, device: str = "cpu",
          log=print) -> tuple[dict, bytes]:
    """Train on the drive's consented samples. Returns the report and the trained weights (not yet saved)."""
    samples = [s for s in drive.training_samples(language) if s.text]
    if len(samples) < min_samples:
        raise DriveError(f"{len(samples)} samples in {language} may be used for training; at least {min_samples} "
                         f"are needed. / Hay {len(samples)} muestras con permiso; se necesitan {min_samples}.")
    waves = {s.id: waveform(s.wav) for s in samples}
    train_set, held_out = split(samples, drive.held_out_before(language))
    minutes = round(sum(len(waves[s.id]) for s in train_set) / RATE / 60, 1)
    log(f"  {len(train_set)} samples to train on ({minutes} min), {len(held_out)} held out to score.")
    # Punctuation isn't scored and the model never writes it; a missing letter or apostrophe matters.
    unwritable = Counter(c for s in samples for c in model.unwritable(s.text) if SCORED.match(c))
    if unwritable:
        shown = ", ".join(f"{c} ({n})" for c, n in unwritable.most_common())
        log(f"  ! {model.name} no puede escribir / can't write: {shown}\n"
            "    Se quitan del entrenamiento y cuentan como errores. / They are left out of training "
            "and count as errors.")
    base = fingerprint(model.net)
    words = drive.charter.words
    before = score(model, held_out, waves, words)
    log(f"  Before / Antes: {before['cer']}% of letters wrong / de letras con error{say_words(before)}")
    deadline = time.monotonic() + hours * 3600 if hours else None
    run = fit(model, train_set, waves, epochs=epochs, lr=lr, top_layers=top_layers, max_seconds=max_seconds,
              deadline=deadline, log=log, device=device)
    after = score(model, held_out, waves, words)
    log(f"  After / Después: {after['cer']}%{say_words(after)}")
    buf = io.BytesIO()
    torch.save(model.delta(), buf)
    report = {
        "language": language,
        "base": model.name,
        "base_sha256": base,
        "created": dt.datetime.now().replace(microsecond=0).isoformat(),
        "aprende": __version__,
        "versions": versions(),
        "unwritable": dict(unwritable.most_common()),
        "trained_on": [s.id for s in train_set],
        "held_out": [s.id for s in held_out],
        "minutes": minutes,
        "settings": {"epochs": epochs, "lr": lr, "top_layers": top_layers, "max_seconds": max_seconds},
        "run": run,
        "before": before,
        "after": after,
    }
    return report, buf.getvalue()
