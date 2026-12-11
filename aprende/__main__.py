"""Command line.

    python -m aprende check DATA_FOLDER
    python -m aprende train DATA_FOLDER --language jmx_Latn

DATA_FOLDER is Sala's data folder, usually on the group's USB drive. The passphrase is asked
for (or read from COMUN_PASSPHRASE, as Sala does).
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
import time
from pathlib import Path

from comun.charter import language_name


def named(code: str) -> str:
    name = language_name(code)
    return name["es"] if name["es"] == name["en"] else f"{name['es']} / {name['en']}"

from .drive import Drive, DriveError, say_words


def unencrypted_swap() -> list[str]:
    """Swap devices other than zram (which stays in RAM). Training memory could be paged out to them."""
    try:
        lines = Path("/proc/swaps").read_text().splitlines()[1:]
    except OSError:
        return []
    return [line.split()[0] for line in lines if line.split() and "zram" not in line.split()[0]]


def open_drive(folder: str) -> Drive:
    root = Path(folder)
    phrase = None
    if (root / ".vault.json").exists():
        phrase = os.environ.get("COMUN_PASSPHRASE") or getpass.getpass("Clave del grupo / Group passphrase: ")
    return Drive(root, phrase)


def check(args) -> None:
    drive = open_drive(args.data)
    print(f"\n  {drive.charter.group}  ({'cifrado / encrypted' if drive.encrypted else 'sin cifrar / not encrypted'})")
    allowed = drive.charter.samples and drive.charter.training
    print("  La carta permite entrenar. / The charter allows training." if allowed else
          "  La carta no permite entrenar. / The charter does not allow training.")
    for language, row in sorted(drive.summary().items()):
        print(f"  {named(language)} ({language}): {row['samples']} muestras / samples, "
              f"{row['train']} con permiso para entrenar / with training consent")
        for model in drive.models(language)[:3]:
            print(f"    modelo / model {model['id']}: {model['before']['cer']}% -> {model['after']['cer']}% "
                  f"({len(model['trained_on'])} muestras / samples){say_words(model['after'])}")
            gone = drive.withdrawn(language, model)
            if gone:
                print(f"    ! Entrenado con {len(gone)} muestra(s) que ya se borraron o perdieron el permiso. "
                      f"Vuelvan a entrenar sin ellas y dejen de usar este modelo.\n"
                      f"      Trained on {len(gone)} sample(s) since deleted or withdrawn. Retrain without them "
                      "and stop using this model.")
    for device in unencrypted_swap():
        print(f"  ! Swap on {device}: memory can be written to disk during training. "
              "Turn it off first (sudo swapoff -a). / Apaguen el swap antes de entrenar.")
    print()


def train(args) -> None:
    from .model import load
    from .train import train as run

    drive = open_drive(args.data)
    drive.check_allowed()
    if unencrypted_swap() and not args.allow_swap:
        sys.exit("Swap is on, so samples could end up on this computer's disk. Run `sudo swapoff -a` first, "
                 "or pass --allow-swap if the swap is encrypted. / Apaguen el swap primero.")
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  {named(args.language)} ({args.language}) · {args.base} · {device}")
    started = time.monotonic()
    model = load(args.base, device)
    layers = None if args.layers == "all" else int(args.layers)
    report, weights = run(drive, args.language, model, epochs=args.epochs, lr=args.lr, top_layers=layers,
                          hours=args.hours, min_samples=args.min_samples, device=device)
    model_id = drive.save_model(args.language, weights, report)
    minutes = round((time.monotonic() - started) / 60)
    lock = " (cifrado / encrypted)" if drive.encrypted else ""
    print(f"\n  Antes / Before:   {report['before']['cer']}% de letras con error / of letters wrong")
    print(f"  Después / After:  {report['after']['cer']}%{say_words(report['after'])}")
    print(f"  Guardado / Saved: models/{args.language}/{model_id}{lock}, {minutes} min")
    print("  El grupo decide en Sala si lo usa. / The group decides in Sala whether to use it.\n")


def main() -> None:
    p = argparse.ArgumentParser(prog="aprende", description="Train a group's own speech model on its drive.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="what the drive holds and allows")
    c.add_argument("data", help="Sala's data folder")
    c.set_defaults(run=check)
    t = sub.add_parser("train", help="fine-tune on samples with training consent")
    t.add_argument("data", help="Sala's data folder")
    t.add_argument("--language", required=True, help="a code from the charter, like jmx_Latn")
    t.add_argument("--base", default="omniASR_CTC_300M", help="Omnilingual CTC model to start from")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--layers", default="8", help="top encoder layers to train, or 'all' (needs a GPU)")
    t.add_argument("--hours", type=float, help="stop after this long, e.g. 8 for one night")
    t.add_argument("--min-samples", type=int, default=10)
    t.add_argument("--device", default="auto", help="auto, cpu or cuda")
    t.add_argument("--allow-swap", action="store_true", help="the swap is encrypted")
    t.set_defaults(run=train)
    args = p.parse_args()
    try:
        args.run(args)
    except DriveError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
