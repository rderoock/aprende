import base64
import json

from comun.storage import Storage, Vault

from aprende.serambi import import_exports

from conftest import PASSPHRASE, speech


def b64(wav):
    return {"mime": "audio/wav", "b64": base64.b64encode(wav).decode()}


def test_teach_export_keeps_consent(tmp_path):
    export = {
        "kind": "teach-export",
        "speakers": [
            {"id": "p1", "consent": {"improve": True, "train": True}},
            {"id": "p2", "consent": {"improve": True, "train": False}},
            {"id": "p3", "consent": {"improve": False, "train": False}},
        ],
        "records": [
            {"speaker_id": "p1", "correction_text": "abc", "correction_audio": "a1"},
            {"speaker_id": "p2", "correction_text": "cab", "correction_audio": "a2"},
            {"speaker_id": "p3", "correction_text": "bca", "correction_audio": "a3"},
            {"speaker_id": "p1", "correction_text": "", "correction_audio": None, "verdict": "accepted"},
        ],
        "audio": {"a1": b64(speech("abc")), "a2": b64(speech("cab")), "a3": b64(speech("bca"))},
    }
    f = tmp_path / "teach.json"
    f.write_text(json.dumps(export))
    store = Storage(tmp_path / "drive", Vault.create(tmp_path / "drive", PASSPHRASE))
    r = import_exports([f], store, "zsm_Latn")
    assert (r.saved, r.training) == (2, 1)
    assert r.skipped == {"no consent to use": 1, "no recording": 1}
    ids = {p.name.split(".")[0] for p in (store.samples_dir / "zsm_Latn").iterdir()}
    uses = sorted(store.sample_uses("zsm_Latn", i) for i in ids)
    assert uses == [["test"], ["test", "train"]]


def test_scene_needs_speaker_confirmation(tmp_path):
    scene = {"turns": [{"text": "abc", "audio": "x"}], "checked": None}
    export = {"kind": "scene-export", "scene": scene, "speaker": {"consent": {"train": True}}, "audio": {"x": b64(speech("abc"))}}
    f = tmp_path / "scene.json"
    f.write_text(json.dumps(export))
    store = Storage(tmp_path / "drive", Vault.create(tmp_path / "drive", PASSPHRASE))
    assert import_exports([f], store, "zsm_Latn").saved == 0
    scene["checked"] = {"by": "p1"}
    f.write_text(json.dumps(export))
    r = import_exports([f], store, "zsm_Latn")
    assert (r.saved, r.training) == (1, 1)


def make_pack(root, consent, checked=True, audio=True):
    (root / "scenes").mkdir(parents=True)
    (root / "audio").mkdir()
    scene = {"id": "s1", "credit": {"told": "Makcik", "checked": {"by": "Makcik"} if checked else None, "consent": consent},
             "turns": [{"text": "abc", "audio": "audio/a1.wav"}, {"text": "cab", "audio": "audio/missing.wav"}, {"text": "bca"}]}
    (root / "scenes" / "s1.json").write_text(json.dumps(scene))
    (root / "pack.json").write_text(json.dumps({"format": "comun-language-pack", "version": 1, "id": "x", "name": "X", "scenes": ["scenes/s1.json"]}))
    if audio:
        (root / "audio" / "a1.wav").write_bytes(speech("abc"))


def test_pack_folder_and_zip_keep_consent(tmp_path):
    import shutil
    make_pack(tmp_path / "pack", {"improve": True, "document": True, "train": True})
    shutil.make_archive(str(tmp_path / "pack"), "zip", tmp_path / "pack")
    for source in (tmp_path / "pack", tmp_path / "pack.zip"):
        d = tmp_path / f"drive-{source.suffix or 'dir'}"
        store = Storage(d, Vault.create(d, PASSPHRASE))
        r = import_exports([source], store, "zsm_Latn")
        assert (r.saved, r.training) == (1, 1)
        assert r.skipped == {"recording missing from file": 1, "no recording": 1}


def test_pack_without_training_consent_only_tests(tmp_path):
    make_pack(tmp_path / "p", {"improve": True, "document": True, "train": False})
    store = Storage(tmp_path / "d", Vault.create(tmp_path / "d", PASSPHRASE))
    r = import_exports([tmp_path / "p"], store, "zsm_Latn")
    assert (r.saved, r.training) == (1, 0)


def test_pack_documentation_only_or_unconfirmed_is_not_used(tmp_path):
    make_pack(tmp_path / "doc", {"document": True})            # kept as documentation, not for models
    make_pack(tmp_path / "unchecked", {"train": True}, checked=False)
    store = Storage(tmp_path / "d", Vault.create(tmp_path / "d", PASSPHRASE))
    r = import_exports([tmp_path / "doc", tmp_path / "unchecked"], store, "zsm_Latn")
    assert r.saved == 0
    assert "no consent to use" in r.skipped and "scene not confirmed by the speaker" in r.skipped


def test_pack_path_cannot_leave_the_pack(tmp_path):
    make_pack(tmp_path / "p", {"train": True})
    (tmp_path / "secret.wav").write_bytes(speech("abc"))
    scene = json.loads((tmp_path / "p/scenes/s1.json").read_text())
    scene["turns"] = [{"text": "abc", "audio": "../secret.wav"}]
    (tmp_path / "p/scenes/s1.json").write_text(json.dumps(scene))
    store = Storage(tmp_path / "d", Vault.create(tmp_path / "d", PASSPHRASE))
    r = import_exports([tmp_path / "p"], store, "zsm_Latn")
    assert r.saved == 0 and r.skipped == {"recording missing from file": 1}
