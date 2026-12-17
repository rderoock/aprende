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
