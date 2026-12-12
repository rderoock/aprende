import pytest

from aprende.drive import Drive, DriveError
from conftest import PASSPHRASE, WORDS


def test_only_samples_with_training_consent_are_read(make_drive):
    drive = Drive(make_drive(consent_every=2), PASSPHRASE)
    assert drive.summary() == {"es": {"samples": len(WORDS), "train": len(WORDS[::2]), "pairs": 0}}
    assert sorted(s.text for s in drive.training_samples("es")) == sorted(WORDS[::2])


def test_the_charter_decides(make_drive):
    drive = Drive(make_drive(training=False), PASSPHRASE)
    with pytest.raises(DriveError, match="does not allow training"):
        drive.training_samples("es")


def test_an_encrypted_drive_needs_the_passphrase(make_drive):
    root = make_drive()
    with pytest.raises(DriveError, match="passphrase"):
        Drive(root)
    with pytest.raises(DriveError, match="Wrong passphrase"):
        Drive(root, "otra clave cualquiera")


def test_models_are_saved_encrypted(make_drive):
    drive = Drive(make_drive(), PASSPHRASE)
    model_id = drive.save_model("es", b"weights", {"before": {"cer": 30}, "after": {"cer": 20}, "trained_on": []})
    files = sorted(p.name for p in (drive.root / "models" / "es").iterdir())
    assert files == [f"{model_id}.json.enc", f"{model_id}.pt.enc"]
    assert drive.models("es")[0]["after"]["cer"] == 20


def test_a_drive_without_encryption_still_works(make_drive):
    drive = Drive(make_drive(encrypt=False))
    assert not drive.encrypted and len(drive.training_samples("es")) == len(WORDS)
