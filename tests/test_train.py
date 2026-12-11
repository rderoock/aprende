import io
import os
import subprocess
import sys
from pathlib import Path

import torch

from aprende.drive import Drive, Sample
from aprende.model import Tiny, waveform
from aprende.train import split, train
from comun.storage import Storage, Vault
from conftest import PASSPHRASE, WORDS, speech

ROOT = Path(__file__).resolve().parent.parent


def test_held_out_samples_stay_held_out_as_the_group_adds_more():
    samples = [Sample(f"20261210-{i:04d}", "es", b"", "x") for i in range(400)]
    _, held = split(samples[:200])
    _, held_later = split(samples)
    assert {s.id for s in held} <= {s.id for s in held_later}
    assert 0.12 < len(held_later) / 400 < 0.28
    assert split(samples) == split(list(reversed(samples)))
    assert len(split(samples[:10])[1]) >= 2


def test_training_lowers_the_loss_and_the_weights_round_trip(make_drive):
    drive = Drive(make_drive(), PASSPHRASE)
    model = Tiny()
    report, weights = train(drive, "es", model, epochs=25, lr=1e-2, top_layers=None, log=lambda *_: None)
    loss = report["run"]["loss"]
    assert loss[-1] < loss[0] * 0.8
    assert len(report["trained_on"]) + len(report["held_out"]) == len(WORDS)
    assert not set(report["trained_on"]) & set(report["held_out"])

    waves = [waveform(speech(w)) for w in WORDS[:3]]
    fresh = Tiny(seed=1)
    fresh.load_delta(torch.load(io.BytesIO(weights), weights_only=True))
    assert fresh.transcribe(waves) == model.transcribe(waves)


def test_command_line_trains_and_writes_only_the_encrypted_model(make_drive):
    root = make_drive()
    before = {p for p in root.rglob("*") if p.is_file()}
    env = dict(os.environ, COMUN_PASSPHRASE=PASSPHRASE, PYTHONPATH=os.pathsep.join(sys.path))
    done = subprocess.run([sys.executable, "-m", "aprende", "train", str(root), "--language", "es", "--base", "tiny",
                           "--epochs", "2", "--allow-swap", "--device", "cpu"],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    added = {p for p in root.rglob("*") if p.is_file()} - before
    assert added and all(p.parent == root / "models" / "es" and p.name.endswith(".enc") for p in added)
    shown = subprocess.run([sys.executable, "-m", "aprende", "check", str(root)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=60)
    assert "14 muestras / samples, 14 con permiso" in shown.stdout and "modelo / model" in shown.stdout


def test_a_small_held_out_set_stays_held_out_when_more_samples_come():
    first = [Sample(f"20261210-{i:04d}", "es", b"", "x") for i in range(10)]
    more = first + [Sample(f"20261211-{i:04d}", "es", b"", "x") for i in range(30)]
    _, held = split(first)
    _, held_later = split(more, keep_out={s.id for s in held})
    assert len(held) >= 2 and {s.id for s in held} <= {s.id for s in held_later}


def test_only_samples_agreed_for_testing_are_held_out():
    samples = [Sample(f"20261210-{i:04d}", "es", b"", "x", uses=("train",) if i % 2 else ("test", "train"))
               for i in range(100)]
    train_set, held = split(samples)
    assert held and all("test" in s.uses for s in held)
    assert len(train_set) + len(held) == 100


def test_the_report_names_letters_the_model_cant_write_and_scores_the_groups_words(make_drive):
    root = make_drive(group_words=["abc", "cab"])
    Storage(root, Vault.unlock(root, PASSPHRASE)).save_sample("es", speech("abc"), "abꞌc, <ab>.", True, train=True)
    drive = Drive(root, PASSPHRASE)
    report, _ = train(drive, "es", Tiny(), epochs=1, lr=1e-2, top_layers=None, log=lambda *_: None)
    assert report["unwritable"] == {"ꞌ": 1}
    assert len(report["base_sha256"]) == 64 and "torch" in report["versions"]
    words = [r for r in (report["before"], report["after"]) if "words" in r]
    assert all(w["words"]["said"] >= w["words"]["heard"] for w in words)


def test_check_warns_about_models_trained_on_deleted_samples(make_drive):
    root = make_drive()
    env = dict(os.environ, COMUN_PASSPHRASE=PASSPHRASE, PYTHONPATH=os.pathsep.join(sys.path))
    trained = subprocess.run([sys.executable, "-m", "aprende", "train", str(root), "--language", "es", "--base", "tiny",
                              "--epochs", "1", "--allow-swap", "--device", "cpu"],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert trained.returncode == 0, trained.stderr
    drive = Drive(root, PASSPHRASE)
    report = drive.models("es")[0]
    assert drive.withdrawn("es", report) == []
    drive.storage.delete_sample("es", report["trained_on"][0])
    assert drive.withdrawn("es", report) == [report["trained_on"][0]]
    shown = subprocess.run([sys.executable, "-m", "aprende", "check", str(root)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=60)
    assert "Trained on 1 sample(s) since deleted or withdrawn" in shown.stdout, shown.stdout


def test_a_second_model_is_scored_on_the_same_samples_as_the_first(make_drive):
    drive = Drive(make_drive(), PASSPHRASE)
    report, weights = train(drive, "es", Tiny(), epochs=1, lr=1e-2, top_layers=None, log=lambda *_: None)
    drive.save_model("es", weights, report)
    again, _ = train(drive, "es", Tiny(), epochs=1, lr=1e-2, top_layers=None, log=lambda *_: None)
    assert set(report["held_out"]) <= set(again["held_out"])
