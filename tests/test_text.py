"""Translation add-ons: pairs from the drive, held out, trained, and saved. Uses a tiny stand-in model."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("peft")
pytest.importorskip("transformers")
spm = pytest.importorskip("sentencepiece")

from comun.storage import Storage, Vault  # noqa: E402

from aprende import text  # noqa: E402
from aprende.drive import Drive, DriveError  # noqa: E402
from conftest import PASSPHRASE, charter_text, speech  # noqa: E402

LANGUAGE, INTO = "jmx_Latn", "es"
NOUNS = ["ñuu", "savi", "yuku", "ñii", "yu'u", "ve'e", "ita", "tnuu"]
SPANISH = ["pueblo", "lluvia", "monte", "uno", "boca", "casa", "flor", "palabra"]
PAIRS = [(f"{a} {b}", f"{x} {y}") for a, x in zip(NOUNS, SPANISH) for b, y in zip(NOUNS[::-1], SPANISH[::-1])][:30]


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory) -> str:
    """A random 2-layer Llama with a small sentencepiece vocabulary: enough to run the real code path."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    folder = tmp_path_factory.mktemp("tiny-llama")
    corpus = folder / "corpus.txt"
    corpus.write_text("\n".join([f"{a} {b}" for a, b in PAIRS] * 4 + ["Translate the user's text into Spanish"] * 4),
                      encoding="utf-8")
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(folder / "tok"), vocab_size=300,
                                   model_type="unigram", character_coverage=1.0, pad_id=3, unk_id=0, bos_id=1,
                                   eos_id=2, byte_fallback=True)
    base = folder / "base"
    base.mkdir()
    shutil.copy(folder / "tok.model", base / "tokenizer.model")
    (base / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizer"}))
    size = spm.SentencePieceProcessor(model_file=str(folder / "tok.model")).get_piece_size()
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                                 bos_token_id=1, eos_token_id=2, pad_token_id=3)).save_pretrained(base)
    return str(base)


def make_text_drive(tmp_path, n=len(PAIRS), teach_every=1, translations=True, encrypt=True) -> Path:
    root = tmp_path / "data"
    store = Storage(root, Vault.create(root, PASSPHRASE) if encrypt else None)
    body = charter_text(True, encrypt).replace("translations: false", f"translations: {str(translations).lower()}")
    (root / "charter.md").write_text(body, encoding="utf-8")
    for i, (said, meant) in enumerate(PAIRS[:n]):
        store.save_sample(LANGUAGE, speech("abc"), said, encrypt, train=False, translation=meant,
                          translation_language=INTO, teach=(i % teach_every == 0))
    return root


def test_only_pairs_with_consent_are_read(tmp_path):
    drive = Drive(make_text_drive(tmp_path, teach_every=2), PASSPHRASE)
    pairs = drive.text_pairs(LANGUAGE, INTO)
    assert sorted(p["text"] for p in pairs) == sorted(a for a, _ in PAIRS[::2])
    assert drive.summary()[LANGUAGE]["pairs"] == len(PAIRS[::2])


def test_the_charter_decides(tmp_path):
    drive = Drive(make_text_drive(tmp_path, translations=False), PASSPHRASE)
    with pytest.raises(DriveError, match="does not keep translations"):
        drive.text_pairs(LANGUAGE, INTO)


def test_pairs_are_held_out_by_hash_and_stay_out():
    pairs = [{"id": f"s{i}", "text": f"a{i}", "translation": f"b{i}"} for i in range(40)]
    train, held = text.split(pairs)
    assert len(held) >= text.MIN_HELD and not {p["id"] for p in train} & {p["id"] for p in held}
    assert text.split(pairs)[1] == held                                     # the same every time
    more, held2 = text.split(pairs, keep_out={train[0]["id"]})
    assert {p["id"] for p in held} <= {p["id"] for p in held2} and train[0]["id"] not in {p["id"] for p in more}
    tiny_train, tiny_held = text.split(pairs[:6])
    assert len(tiny_held) == text.MIN_HELD and len(tiny_train) == 2


def test_both_directions_are_taught():
    rows = text.examples([{"id": "1", "text": "ñuu", "translation": "pueblo"}], LANGUAGE, INTO)
    assert rows == [("ñuu", INTO, "pueblo"), ("pueblo", LANGUAGE, "ñuu")]


def test_chrf_rewards_overlap():
    assert text.chrf("la casa grande", "la casa grande") == 100.0
    assert text.chrf("la casa grande", "la casa") < 100.0
    assert text.chrf("la casa grande", "xyz") < text.chrf("la casa grande", "la casa grande y roja")
    assert text.chrf("", "") == 100.0 and text.chrf("a", "") == 0.0


def test_training_makes_an_addon_that_is_saved_encrypted(tmp_path, tiny_base):
    drive = Drive(make_text_drive(tmp_path), PASSPHRASE)
    seen = {}

    def fake_convert(adapter: Path, base: str, work: Path) -> bytes:
        seen["files"] = sorted(p.name for p in adapter.iterdir())
        seen["base"] = base
        return b"GGUF-addon"

    model = text.TextModel(tiny_base, "cpu", drive.charter.words)
    report, gguf = text.train(drive, LANGUAGE, INTO, model, epochs=2, lr=1e-3, rank=4, min_pairs=10,
                              log=lambda *_: None, convert=fake_convert)
    assert gguf == b"GGUF-addon" and "adapter_model.safetensors" in seen["files"] and seen["base"] == tiny_base
    assert report["kind"] == "text" and report["language"] == LANGUAGE and report["into"] == INTO
    assert not set(report["trained_on"]) & set(report["held_out"])
    assert len(report["trained_on"]) + len(report["held_out"]) == len(PAIRS)
    assert report["run"]["loss"][-1] < report["run"]["loss"][0]
    assert {"chrf", "from", "into", "n"} <= set(report["before"]) and report["after"]["n"] == len(report["held_out"])

    addon_id = drive.save_addon(LANGUAGE, gguf, report)
    folder = drive.root / "addons" / LANGUAGE
    assert sorted(p.name for p in folder.iterdir()) == [f"{addon_id}.gguf.enc", f"{addon_id}.json.enc"]
    assert b"GGUF-addon" not in (folder / f"{addon_id}.gguf.enc").read_bytes()
    assert drive.storage.read_addon(LANGUAGE, addon_id) == b"GGUF-addon"
    [listed] = drive.storage.list_addons()
    assert listed["id"] == addon_id and listed["pairs"] == len(report["trained_on"]) and listed["withdrawn"] == 0
    assert drive.withdrawn_pairs(report) == []


def test_a_second_addon_is_scored_on_the_same_sentences_and_more(tmp_path, tiny_base):
    drive = Drive(make_text_drive(tmp_path), PASSPHRASE)
    model = text.TextModel(tiny_base, "cpu")
    first, gguf = text.train(drive, LANGUAGE, INTO, model, epochs=1, lr=1e-3, rank=4, min_pairs=10,
                             log=lambda *_: None, convert=lambda *_: b"x")
    drive.save_addon(LANGUAGE, gguf, first)
    model = text.TextModel(tiny_base, "cpu")
    second, _ = text.train(drive, LANGUAGE, INTO, model, epochs=1, lr=1e-3, rank=4, min_pairs=10,
                           log=lambda *_: None, convert=lambda *_: b"x")
    assert set(first["held_out"]) <= set(second["held_out"])


def test_a_withdrawn_pair_is_flagged(tmp_path, tiny_base):
    drive = Drive(make_text_drive(tmp_path), PASSPHRASE)
    report, gguf = text.train(drive, LANGUAGE, INTO, text.TextModel(tiny_base, "cpu"), epochs=1, lr=1e-3, rank=4,
                              min_pairs=10, log=lambda *_: None, convert=lambda *_: b"x")
    drive.save_addon(LANGUAGE, gguf, report)
    gone = report["trained_on"][0]
    assert drive.storage.delete_sample(LANGUAGE, gone)
    assert drive.withdrawn_pairs(report) == [gone]
    assert drive.storage.list_addons()[0]["withdrawn"] == 1


def test_too_few_pairs_are_refused(tmp_path, tiny_base):
    drive = Drive(make_text_drive(tmp_path, n=6), PASSPHRASE)
    with pytest.raises(DriveError, match="at least 20"):
        text.train(drive, LANGUAGE, INTO, text.TextModel(tiny_base, "cpu"), log=lambda *_: None)


LLAMA_CPP = os.environ.get("COMUN_LLAMA_CPP")
LLAMA_SERVER = os.environ.get("COMUN_LLAMA_SERVER")


@pytest.mark.skipif(not (LLAMA_CPP and LLAMA_SERVER), reason="needs llama.cpp's source (COMUN_LLAMA_CPP) and "
                                                             "llama-server (COMUN_LLAMA_SERVER)")
def test_llama_server_loads_the_converted_addon_and_applies_it_per_request(tmp_path, tiny_base):
    """The real converter, and the real llama-server: off by default, on for one request."""
    import socket
    import time

    import httpx

    drive = Drive(make_text_drive(tmp_path), PASSPHRASE)
    report, gguf = text.train(drive, LANGUAGE, INTO, text.TextModel(tiny_base, "cpu"), epochs=3, lr=5e-3, rank=8,
                              min_pairs=10, log=lambda *_: None)
    assert gguf[:4] == b"GGUF"
    base_gguf = tmp_path / "base.gguf"
    subprocess.run([sys.executable, f"{LLAMA_CPP}/convert_hf_to_gguf.py", tiny_base, "--outfile", str(base_gguf),
                    "--outtype", "f16"], check=True, capture_output=True, env=dict(os.environ, PYTHONPATH=f"{LLAMA_CPP}/gguf-py"))
    addon = tmp_path / "addon.gguf"
    addon.write_bytes(gguf)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([LLAMA_SERVER, "-m", str(base_gguf), "--lora-scaled", f"{addon}:0.0", "--host",
                               "127.0.0.1", "--port", str(port), "-c", "512"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                if httpx.get(url + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(1)

        def ask(**extra):
            body = {"prompt": "ñuu savi", "n_predict": 12, "temperature": 0, "seed": 1, **extra}
            return httpx.post(url + "/completion", json=body, timeout=60).json()["content"]

        off, default, on = ask(lora=[{"id": 0, "scale": 0.0}]), ask(), ask(lora=[{"id": 0, "scale": 1.0}])
        assert off == default and on != off
    finally:
        server.terminate()
        server.wait(timeout=10)
