"""Speech models Aprende can fine-tune: Omnilingual's CTC models, and a tiny one for tests.

A model here has five methods: loss(waves, texts), transcribe(waves), train_only(top_layers),
delta() and load_delta(state). The delta is only the parameters that were trained, so a
group's model is a few hundred MB on top of the public base model instead of a full copy.
"""

from __future__ import annotations

import hashlib
import io
import unicodedata
import wave

import numpy as np
import torch
from torch import nn

RATE = 16000


def waveform(wav: bytes) -> torch.Tensor:
    """16 kHz mono 16-bit WAV (what Sala saves) as a float tensor with zero mean and unit variance."""
    with wave.open(io.BytesIO(wav)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("expected 16 kHz mono 16-bit WAV")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    x = torch.from_numpy(x.copy())
    return nn.functional.layer_norm(x, x.shape)


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def fingerprint(net: nn.Module) -> str:
    """SHA-256 of a model's weights, so a report says exactly which base model it started from."""
    h = hashlib.sha256()
    for name, t in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def ctc_collapse(ids: torch.Tensor) -> torch.Tensor:
    keep = torch.ones_like(ids, dtype=torch.bool)
    keep[1:] = ids[1:] != ids[:-1]
    return ids[keep]


class Omnilingual:
    """A CTC model from Meta's Omnilingual ASR (omniASR_CTC_300M, omniASR_CTC_1B, ...), via fairseq2."""

    def __init__(self, card: str, device: str = "cpu"):
        if "_CTC_" not in card:
            raise ValueError(f"{card}: only the CTC models can be fine-tuned here, like omniASR_CTC_300M.")
        from fairseq2.data.tokenizers.hub import load_tokenizer
        from fairseq2.models.hub import load_model
        from fairseq2.nn.batch_layout import BatchLayout

        self.name = card
        self.device = torch.device(device)
        self._layout = BatchLayout.of
        self.net = load_model(card, device=self.device, dtype=torch.float32)
        tokenizer = load_tokenizer(card)
        self._encode = tokenizer.create_encoder()
        self._decode = tokenizer.create_decoder(skip_special_tokens=True)
        self._unk = tokenizer.vocab_info.unk_idx
        self._pad = tokenizer.vocab_info.pad_idx or 0
        self._unwritable: dict[str, bool] = {}

    def train(self) -> None:
        self.net.train()

    def eval(self) -> None:
        self.net.eval()

    def _audio(self, waves: list[torch.Tensor]):
        lens = [len(w) for w in waves]
        x = torch.zeros(len(waves), max(lens))
        for i, w in enumerate(waves):
            x[i, : len(w)] = w
        x = x.to(self.device)
        return x, self._layout(x, lens)

    def tokens(self, text: str) -> torch.Tensor:
        ids = self._encode(clean(text))
        return ids[ids != self._unk] if self._unk is not None else ids

    def unwritable(self, text: str) -> list[str]:
        """Characters of `text` this model has no token for. They are dropped from training."""
        if self._unk is None:
            return []
        out = []
        for c in clean(text).replace(" ", ""):
            if c not in self._unwritable:
                self._unwritable[c] = self._unk in self._encode(c).tolist()
            if self._unwritable[c]:
                out.append(c)
        return out

    def loss(self, waves: list[torch.Tensor], texts: list[str]) -> tuple[torch.Tensor, int]:
        """CTC loss summed over the batch, and the number of target tokens to divide it by."""
        x, x_layout = self._audio(waves)
        ids = [self.tokens(t) for t in texts]
        y = torch.full((len(ids), max(len(i) for i in ids)), self._pad, dtype=torch.int64)
        for i, t in enumerate(ids):
            y[i, : len(t)] = t
        y = y.to(self.device)
        loss = self.net(x, x_layout, y, self._layout(y, [len(t) for t in ids]))
        return loss, sum(len(t) for t in ids)

    @torch.no_grad()
    def transcribe(self, waves: list[torch.Tensor]) -> list[str]:
        x, x_layout = self._audio(waves)
        logits, out = self.net(x, x_layout)
        best = logits.argmax(-1)
        return [self._decode(ctc_collapse(best[i, :n])) for i, n in enumerate(out.seq_lens)]

    def train_only(self, top_layers: int | None) -> list[nn.Parameter]:
        """Train the output layer and the top `top_layers` encoder layers; None trains all but the
        feature extractor, which is always frozen (as in Meta's recipe)."""
        for p in self.net.parameters():
            p.requires_grad = top_layers is None
        if top_layers is not None:
            layers = list(self.net.encoder.layers)
            parts = [self.net.final_proj, *layers[len(layers) - min(top_layers, len(layers)):]]
            if getattr(self.net.encoder, "layer_norm", None) is not None:
                parts.append(self.net.encoder.layer_norm)
            for part in parts:
                for p in part.parameters():
                    p.requires_grad = True
        for p in self.net.encoder_frontend.feature_extractor.parameters():
            p.requires_grad = False
        return [p for p in self.net.parameters() if p.requires_grad]

    def delta(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.net.named_parameters() if p.requires_grad}

    def load_delta(self, state: dict[str, torch.Tensor]) -> None:
        _load(self.net, state)


class Tiny:
    """A small CTC model over letters, for testing the training loop without downloading anything."""

    LETTERS = " abcdefghijklmnopqrstuvwxyzñ'"

    def __init__(self, seed: int = 0):
        torch.manual_seed(seed)
        self.name = "tiny"
        self.net = nn.ModuleDict({
            "frontend": nn.Conv1d(1, 32, kernel_size=400, stride=160),
            "encoder": nn.GRU(32, 64, batch_first=True),
            "final_proj": nn.Linear(64, len(self.LETTERS) + 1),   # 0 is the CTC blank
        })

    def train(self) -> None:
        self.net.train()

    def eval(self) -> None:
        self.net.eval()

    def _logits(self, waves):
        lens = [len(w) for w in waves]
        x = torch.zeros(len(waves), 1, max(lens))
        for i, w in enumerate(waves):
            x[i, 0, : len(w)] = w
        h = torch.relu(self.net["frontend"](x)).transpose(1, 2)
        h, _ = self.net["encoder"](h)
        frames = [max(1, (n - 400) // 160 + 1) for n in lens]
        return self.net["final_proj"](h), frames

    def tokens(self, text: str) -> torch.Tensor:
        return torch.tensor([self.LETTERS.index(c) + 1 for c in clean(text) if c in self.LETTERS])

    def unwritable(self, text: str) -> list[str]:
        return [c for c in clean(text) if c not in self.LETTERS]

    def loss(self, waves, texts):
        logits, frames = self._logits(waves)
        ids = [self.tokens(t) for t in texts]
        log_probs = logits.log_softmax(-1).transpose(0, 1)
        loss = nn.functional.ctc_loss(log_probs, torch.cat(ids), torch.tensor(frames),
                                      torch.tensor([len(i) for i in ids]), reduction="sum", zero_infinity=True)
        return loss, sum(len(i) for i in ids)

    @torch.no_grad()
    def transcribe(self, waves):
        logits, frames = self._logits(waves)
        out = []
        for i, n in enumerate(frames):
            ids = ctc_collapse(logits[i, :n].argmax(-1))
            out.append("".join(self.LETTERS[j - 1] for j in ids.tolist() if j > 0).strip())
        return out

    def train_only(self, top_layers):
        for name, p in self.net.named_parameters():
            p.requires_grad = top_layers is None or not name.startswith("frontend")
        return [p for p in self.net.parameters() if p.requires_grad]

    def delta(self):
        return {n: p.detach().clone() for n, p in self.net.named_parameters() if p.requires_grad}

    def load_delta(self, state):
        _load(self.net, state)


def _load(net: nn.Module, state: dict[str, torch.Tensor]) -> None:
    names = dict(net.named_parameters())
    unknown = set(state) - set(names)
    if unknown:
        raise ValueError(f"This model does not fit the base: {sorted(unknown)[:3]}")
    with torch.no_grad():
        for name, value in state.items():
            names[name].copy_(value)


def load(base: str, device: str = "cpu", weights: bytes | None = None):
    """The base model, with a group's trained weights on top if given."""
    model = Tiny() if base == "tiny" else Omnilingual(base, device)
    if weights is not None:
        # weights_only: a model file from a drive is data, never code to run.
        model.load_delta(torch.load(io.BytesIO(weights), weights_only=True, map_location="cpu"))
    return model
