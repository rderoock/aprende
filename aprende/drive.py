"""A Sala data folder: the charter it carries, its vault, and the samples people agreed to train on.

Everything read from the drive stays in memory. The only things written back are the trained
model and its report, encrypted like the rest of the drive.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import secrets
import wave
from dataclasses import dataclass
from pathlib import Path

from comun.charter import CharterError, load_charter
from comun.storage import Storage, Vault, VaultError


class DriveError(Exception):
    pass


def say_words(score: dict) -> str:
    """How a score did on the group's own words, for printing."""
    w = score.get("words")
    return f"; palabras del grupo / group's words: {w['heard']} de / of {w['said']}" if w else ""


@dataclass
class Sample:
    id: str
    language: str
    wav: bytes
    text: str
    uses: tuple[str, ...] = ("test", "train")

    @property
    def seconds(self) -> float:
        with wave.open(io.BytesIO(self.wav)) as w:
            return w.getnframes() / w.getframerate()


class Drive:
    def __init__(self, root: str | Path, passphrase: str | None = None):
        self.root = Path(root)
        if not (self.root / "charter.md").exists():
            raise DriveError(f"No charter.md in {self.root}. Start Sala once with this data folder; "
                             "it copies the charter there. / Inicien Sala una vez con esta carpeta de datos.")
        try:
            self.charter = load_charter(self.root / "charter.md")
        except CharterError as exc:
            raise DriveError(f"The drive's charter does not load: {exc}") from None
        self.encrypted = Vault.exists(self.root)
        vault = None
        if self.encrypted:
            if passphrase is None:
                raise DriveError("This drive is encrypted; the group's passphrase is needed.")
            try:
                vault = Vault.unlock(self.root, passphrase)
            except VaultError as exc:
                raise DriveError(str(exc)) from None
        self.storage = Storage(self.root, vault)

    def check_allowed(self) -> None:
        if not (self.charter.samples and self.charter.training):
            raise DriveError("The charter does not allow training on samples. The group can change the "
                             "training rule by vote in Sala. / La carta no permite entrenar con las muestras.")

    def check_text_allowed(self) -> None:
        if not (self.charter.samples and self.charter.translations):
            raise DriveError("The charter does not keep translations with samples. The group can change the "
                             "translations rule by vote in Sala. / La carta no guarda traducciones con las muestras.")

    def summary(self) -> dict[str, dict[str, int]]:
        """Per language: how many samples there are, how many may be used for training, and how many
        translation pairs may teach the text model."""
        out: dict[str, dict[str, int]] = {}
        for item in self.storage.list_samples():
            row = out.setdefault(item["language"], {"samples": 0, "train": 0, "pairs": 0})
            row["samples"] += 1
            if "train" in self.storage.sample_uses(item["language"], item["id"]):
                row["train"] += 1
        for pair in self.storage.translation_pairs():
            out.setdefault(pair["language"], {"samples": 0, "train": 0, "pairs": 0})["pairs"] += 1
        return out

    def text_pairs(self, language: str, into: str) -> list[dict]:
        """Sentences in `language` with their translation into `into`, whose speaker agreed to teach the
        text model. Read into memory, never copied."""
        self.check_text_allowed()
        return [p for p in self.storage.translation_pairs(into) if p["language"] == language and p["text"].strip()
                and p["translation"].strip()]

    def addons(self, language: str) -> list[dict]:
        """Reports of the translation add-ons trained for `language`, newest first."""
        return [(self.storage.addon_report(language, a["id"]) or {}) | {"id": a["id"]}
                for a in self.storage.list_addons() if a["language"] == language]

    def withdrawn_pairs(self, report: dict) -> list[str]:
        """Pairs this add-on was trained on that have since been deleted or lost their consent. An add-on
        can't forget them; the group has to retrain without them and stop using it."""
        now = {p["id"] for p in self.storage.translation_pairs()}
        return [i for i in report.get("trained_on", []) if i not in now]

    def save_addon(self, language: str, gguf: bytes, report: dict) -> str:
        return self.storage.save_addon(language, gguf, report)

    def training_samples(self, language: str) -> list[Sample]:
        """Samples in `language` whose speaker agreed to training. Read into memory, never copied."""
        self.check_allowed()
        out = []
        for item in self.storage.list_samples():
            if item["language"] != language:
                continue
            uses = tuple(self.storage.sample_uses(language, item["id"]))
            if "train" not in uses:
                continue
            found = self.storage.read_sample(language, item["id"])
            if found:
                out.append(Sample(item["id"], language, found[0], found[1].strip(), uses))
        return out

    def consented(self, language: str) -> set[str]:
        """Ids of the samples in `language` that may be trained on today."""
        return {item["id"] for item in self.storage.list_samples() if item["language"] == language
                and "train" in self.storage.sample_uses(language, item["id"])}

    def held_out_before(self, language: str) -> set[str]:
        """Samples earlier models were scored on. They stay held out, so scores stay comparable."""
        return {i for report in self.models(language) for i in report.get("held_out", [])}

    def withdrawn(self, language: str, report: dict) -> list[str]:
        """Samples this model was trained on that have since been deleted or lost their consent.
        A trained model can't forget them; the group has to retrain without them and stop using it."""
        now = self.consented(language)
        return [i for i in report.get("trained_on", []) if i not in now]

    def save_model(self, language: str, weights: bytes, report: dict) -> str:
        """Write a trained model and its report to data/models/<language>/, encrypted if the drive is."""
        folder = self.storage.models_dir / language
        folder.mkdir(parents=True, exist_ok=True)
        model_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        self._write(folder / f"{model_id}.pt", weights)
        self._write(folder / f"{model_id}.json", json.dumps(report, ensure_ascii=False, indent=1).encode())
        return model_id

    def _write(self, path: Path, data: bytes) -> None:
        if self.encrypted:
            path, data = path.with_name(path.name + ".enc"), self.storage.vault.seal(data)
        path.write_bytes(data)

    def read_weights(self, language: str, model_id: str) -> bytes:
        if not (model_id.replace("-", "").isalnum() and language.replace("_", "").isalnum()):
            raise DriveError("Not a model id.")
        path = self.storage.models_dir / language / f"{model_id}.pt"
        if path.with_name(path.name + ".enc").exists():
            return self.storage.vault.open(path.with_name(path.name + ".enc").read_bytes())
        if path.exists():
            return path.read_bytes()
        raise DriveError(f"No model {model_id} for {language}.")

    def models(self, language: str) -> list[dict]:
        """Reports of the models trained for `language`, newest first."""
        folder = self.storage.models_dir / language
        out = []
        for path in sorted(folder.glob("*.json*"), reverse=True):
            raw = path.read_bytes()
            if path.name.endswith(".enc"):
                raw = self.storage.vault.open(raw)
            out.append(json.loads(raw) | {"id": path.name.split(".")[0]})
        return out
