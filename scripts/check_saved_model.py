"""Load the newest model Aprende saved to a drive and check it hears the held-out samples as its report says.

    python scripts/check_saved_model.py /tmp/drive jmx_Latn
"""
import os
import sys

from aprende.drive import Drive
from aprende.model import load, waveform
from aprende.train import score

root, language = sys.argv[1], sys.argv[2]
drive = Drive(root, os.environ.get("COMUN_PASSPHRASE"))
report = drive.models(language)[0]
model = load(report["base"], "cpu", drive.read_weights(language, report["id"]))
samples = {s.id: s for s in drive.training_samples(language)}
held = [samples[i] for i in report["held_out"]]
again = score(model, held, {s.id: waveform(s.wav) for s in held})
same = sum(a["heard"] == b["heard"] for a, b in zip(again["samples"], report["after"]["samples"]))
print(f"{same}/{len(held)} held-out samples heard as in the report ({again['cer']}% vs {report['after']['cer']}%)")
sys.exit(0 if same == len(held) else 1)
