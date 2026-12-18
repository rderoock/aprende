"""Put recordings from Serambi (Enseña Común) on a Sala drive for Aprende.

    COMUN_PASSPHRASE=... python scripts/serambi_drive.py zsm_Latn /media/drive/data export1.json scene2.json
    python scripts/serambi_drive.py zsm_Latn /tmp/drive export.json --charter charter.md   # new drive

Files can be Serambi exports (.json), or a language pack (a .zip, or a folder with pack.json).
The language is the Omnilingual code Aprende trains for. Only recordings whose speaker agreed to tool testing
or training are copied, with training allowed only where they agreed to training. See aprende/serambi.py.
"""
import argparse
import os
from pathlib import Path

from comun.storage import Storage, Vault

from aprende.serambi import import_exports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("language")
    ap.add_argument("folder", type=Path)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--charter", type=Path, help="needed only for a new drive")
    args = ap.parse_args()
    passphrase = os.environ["COMUN_PASSPHRASE"]
    if Vault.exists(args.folder):
        vault = Vault.unlock(args.folder, passphrase)
    else:
        if not args.charter:
            raise SystemExit("No drive there yet. Pass --charter to create one.")
        args.folder.mkdir(parents=True, exist_ok=True)
        vault = Vault.create(args.folder, passphrase)
        (args.folder / "charter.md").write_text(args.charter.read_text(encoding="utf-8"), encoding="utf-8")
    r = import_exports(args.files, Storage(args.folder, vault), args.language)
    print(f"{args.language}: saved {r.saved} samples ({r.training} with training consent).")
    for why, n in sorted(r.skipped.items()):
        print(f"  skipped {n}: {why}")


if __name__ == "__main__":
    main()
