"""Train a translation add-on for the text model Sala runs, on a group's own translations.

The add-on is a LoRA: a few tens of megabytes that sit on top of the public model and change how it
translates to and from the group's language. It is trained on the sentences people recorded in Sala
together with their translations, only where the speaker agreed that the pair may teach the text
model. A fifth of the pairs is held out and never trained on, so the add-on can be compared with the
model alone on sentences it has not seen.

Aprende does the training; Sala does the judging. The automatic score here is rough (a letter-overlap
measure on the full-size model), and Sala runs a smaller version of the model. So Sala makes speakers
compare the two models' translations side by side before the group can vote to use the add-on.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable

from comun.memdir import memory_dir
from comun.prompts import clean, workshop_messages

from . import __version__
from .drive import Drive, DriveError
from .train import versions

BASE = "Qwen/Qwen3-4B"      # the text model Sala installs by default, as Hugging Face names it
HELD_OUT = 0.2
MIN_HELD = 4
THINK_OFF = "<think>\n\n</think>\n\n"     # what Qwen3 writes first when told /no_think


def split(pairs: list[dict], keep_out: set[str] = frozenset()) -> tuple[list[dict], list[dict]]:
    """(train, held_out). About one pair in five is held out, picked by a hash of its sample id, and so is
    any pair an earlier add-on was scored on, so the held-out set only grows. At least MIN_HELD are held
    out when there are enough. A pair is held out in both directions or in neither."""
    def h(p: dict) -> int:
        return int(hashlib.sha256(p["id"].encode()).hexdigest()[:8], 16)

    held = [p for p in pairs if h(p) % round(1 / HELD_OUT) == 0 or p["id"] in keep_out]
    if len(held) < MIN_HELD:
        ids = {p["id"] for p in held}
        held += sorted((p for p in pairs if p["id"] not in ids), key=h)[: MIN_HELD - len(held)]
    ids = {p["id"] for p in held}
    return sorted((p for p in pairs if p["id"] not in ids), key=lambda p: p["id"]), sorted(held, key=lambda p: p["id"])


def examples(pairs: list[dict], language: str, into: str) -> list[tuple[str, str, str]]:
    """(text, language to translate into, the group's translation), in both directions."""
    out = []
    for p in pairs:
        out.append((p["text"], into, p["translation"]))
        out.append((p["translation"], language, p["text"]))
    return out


def chrf(reference: str, hypothesis: str, order: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score, 0 to 100, as in the chrF measure for translation: how much of the
    reference's letter sequences the translation has, and how much of the translation is in the reference."""
    ref, hyp = "".join(reference.split()), "".join(hypothesis.split())
    if not ref or not hyp:
        return 100.0 if ref == hyp else 0.0
    scores = []
    for n in range(1, order + 1):
        r = Counter(ref[i: i + n] for i in range(len(ref) - n + 1))
        h = Counter(hyp[i: i + n] for i in range(len(hyp) - n + 1))
        if not r or not h:
            continue
        match = sum((r & h).values())
        p, q = match / sum(h.values()), match / sum(r.values())
        scores.append((p, q))
    if not scores:
        return 0.0
    p = sum(x for x, _ in scores) / len(scores)
    q = sum(y for _, y in scores) / len(scores)
    return 0.0 if p + q == 0 else round(100 * (1 + beta ** 2) * p * q / (beta ** 2 * p + q), 1)


class TextModel:
    """The text model, with room for one add-on. Needs torch, transformers and peft."""

    def __init__(self, base: str = BASE, device: str = "cpu", words=(), no_think: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name, self.words, self.device = base, tuple(words), torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if device.startswith(("cuda", "mps")) else torch.float32
        self.net = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(self.device)
        template = self.tok.chat_template or ""
        self.no_think = no_think and "<think>" in template
        self.end = "<|im_end|>" if "<|im_end|>" in template else self.tok.eos_token
        self.adapter = False
        self._autocast = dtype != torch.float32

    # -- prompts, in the shape Sala sends them ----------------------------------------

    def prompt(self, text: str, target: str) -> str:
        messages = workshop_messages("translate", text, target, self.words, (), self.no_think)
        if self.tok.chat_template:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def answer(self, translation: str) -> str:
        return (THINK_OFF if self.no_think else "") + translation + (self.end or "")

    # -- training ------------------------------------------------------------------

    def add_adapter(self, rank: int = 16) -> None:
        from peft import LoraConfig, get_peft_model
        self.net = get_peft_model(self.net, LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        self.adapter = True

    def batch(self, rows: list[tuple[str, str, str]]):
        import torch
        ids, labels = [], []
        for text, target, translation in rows:
            start = self.tok(self.prompt(text, target), add_special_tokens=False)["input_ids"]
            reply = self.tok(self.answer(translation), add_special_tokens=False)["input_ids"]
            ids.append(start + reply)
            labels.append([-100] * len(start) + reply)
        width = max(map(len, ids))
        pad = self.tok.pad_token_id
        x = torch.tensor([[pad] * (width - len(i)) + i for i in ids])        # left padding, as for generation
        y = torch.tensor([[-100] * (width - len(i)) + i for i in labels])
        mask = torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids])
        return x.to(self.device), mask.to(self.device), y.to(self.device)

    def fit(self, rows, *, epochs: int, lr: float, batch_size: int = 4, log=print, deadline: float | None = None) -> dict:
        import time

        import torch
        params = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        steps_total = epochs * -(-len(rows) // batch_size)
        warmup = max(1, steps_total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warmup, max(0.0, (steps_total - s) / max(1, steps_total - warmup))))
        rng, history, steps, stopped = random.Random(0), [], 0, False
        for epoch in range(1, epochs + 1):
            self.net.train()
            order = rows[:]
            rng.shuffle(order)
            losses = []
            for i in range(0, len(order), batch_size):
                x, mask, y = self.batch(order[i: i + batch_size])
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self._autocast):
                    loss = self.net(input_ids=x, attention_mask=mask, labels=y).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                losses.append(loss.item())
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

    # -- translating -----------------------------------------------------------------

    def translate(self, items: list[tuple[str, str]], use_adapter: bool, batch_size: int = 4) -> list[str]:
        """Greedy translations of (text, target language) items, with the add-on on or off."""
        import torch
        self.net.eval()
        out = []
        for i in range(0, len(items), batch_size):
            part = items[i: i + batch_size]
            enc = self.tok([self.prompt(t, lang) for t, lang in part], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            longest = max(len(t) for t, _ in part)
            room = self.adapter and not use_adapter
            with torch.no_grad(), (self.net.disable_adapter() if room else contextlib.nullcontext()):
                made = self.net.generate(**enc, max_new_tokens=min(256, 24 + 2 * longest), do_sample=False,
                                         pad_token_id=self.tok.pad_token_id)
            for row in made[:, enc["input_ids"].shape[1]:]:
                out.append(clean(self.tok.decode(row, skip_special_tokens=True)).strip())
        return out

    def save_adapter(self, folder: Path) -> None:
        self.net.save_pretrained(str(folder))


def score(model: TextModel, held_out: list[dict], language: str, into: str, use_adapter: bool) -> dict:
    """Mean chrF on the held-out pairs, in each direction."""
    asks = [(p["text"], into) for p in held_out] + [(p["translation"], language) for p in held_out]
    refs = [p["translation"] for p in held_out] + [p["text"] for p in held_out]
    scores = [chrf(r, h) for r, h in zip(refs, model.translate(asks, use_adapter))]
    n = len(held_out)
    mean = lambda xs: round(sum(xs) / max(len(xs), 1), 1)  # noqa: E731
    return {"chrf": mean(scores), "from": mean(scores[:n]), "into": mean(scores[n:]), "n": n}


# -- converting the add-on to the file llama-server loads --------------------------------

def llama_cpp() -> Path:
    """llama.cpp's source, which has the converter. Installed by scripts/install.sh --text."""
    here = Path(__file__).resolve().parent.parent
    for place in (os.environ.get("COMUN_LLAMA_CPP"), here / "llama.cpp",
                  Path(os.environ.get("COMUN_HOME", Path.home() / "comun-engines")) / "src" / "llama.cpp"):
        if place and (Path(place) / "convert_lora_to_gguf.py").exists():
            return Path(place)
    raise DriveError("llama.cpp's converter was not found. Run scripts/install.sh --text, or set COMUN_LLAMA_CPP. "
                     "/ No se encontró el convertidor de llama.cpp.")


def base_folder(base: str) -> str:
    """A folder with the base model's config: itself if it is a folder, else its copy in the local cache."""
    if Path(base).is_dir():
        return base
    from huggingface_hub import snapshot_download
    return snapshot_download(base, local_files_only=True, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja"])


def to_gguf(adapter: Path, base: str, work: Path) -> bytes:
    source = llama_cpp()
    out = work / "addon.gguf"
    env = dict(os.environ, PYTHONPATH=str(source / "gguf-py"))
    done = subprocess.run([sys.executable, str(source / "convert_lora_to_gguf.py"), "--base", base_folder(base),
                           "--outfile", str(out), "--outtype", "f16", str(adapter)],
                          capture_output=True, text=True, env=env)
    if done.returncode != 0 or not out.exists():
        raise DriveError("Could not convert the add-on to GGUF:\n" + "\n".join(done.stderr.splitlines()[-8:]))
    return out.read_bytes()


# -- the whole run -------------------------------------------------------------------

def train(drive: Drive, language: str, into: str, model: TextModel, *, epochs: int = 4, lr: float = 2e-4,
          rank: int = 16, hours: float | None = None, min_pairs: int = 20, log=print,
          convert: Callable[[Path, str, Path], bytes] = to_gguf) -> tuple[dict, bytes]:
    """Train on the drive's consented pairs. Returns the report and the GGUF add-on (not yet saved)."""
    import time
    pairs = drive.text_pairs(language, into)
    if len(pairs) < min_pairs:
        raise DriveError(f"{len(pairs)} translation pairs in {language} may teach the text model; at least "
                         f"{min_pairs} are needed. / Hay {len(pairs)} pares con permiso; se necesitan {min_pairs}.")
    keep_out = {i for a in drive.addons(language) for i in a.get("held_out", [])}
    train_set, held_out = split(pairs, keep_out)
    log(f"  {len(train_set)} pairs to train on (both directions), {len(held_out)} held out to score.")
    model.add_adapter(rank)
    before = score(model, held_out, language, into, use_adapter=False)
    log(f"  Before / Antes: {before['chrf']} of 100")
    deadline = time.monotonic() + hours * 3600 if hours else None
    run = model.fit(examples(train_set, language, into), epochs=epochs, lr=lr, log=log, deadline=deadline)
    after = score(model, held_out, language, into, use_adapter=True)
    log(f"  After / Después: {after['chrf']} of 100")
    # The adapter is written to RAM only, converted, read back, and removed.
    work = Path(tempfile.mkdtemp(prefix="aprende-", dir=memory_dir()))
    try:
        os.chmod(work, 0o700)
        model.save_adapter(work / "adapter")
        gguf = convert(work / "adapter", model.name, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    report = {
        "kind": "text",
        "language": language,
        "into": into,
        "base": model.name,
        "created": dt.datetime.now().replace(microsecond=0).isoformat(),
        "aprende": __version__,
        "versions": versions() | {k: v for k, v in _libs().items()},
        "trained_on": [p["id"] for p in train_set],
        "held_out": [p["id"] for p in held_out],
        "settings": {"epochs": epochs, "lr": lr, "rank": rank},
        "run": run,
        "before": before,
        "after": after,
    }
    return report, gguf


def _libs() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in ("transformers", "peft"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out
