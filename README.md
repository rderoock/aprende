# Aprende Común

[Español](LEEME.md)

Aprende Común helps a group's own computers understand its language better. From recordings people agree to share, it trains a speech model that hears the group better, and a small add-on that teaches the text model to translate the group's words. The group votes on whether to use either one.

**Early prototype.** It has been run on public recordings, not yet with a group. See [what has been tested](#what-has-been-tested).

## How it works for a group

1. In [Sala Común](https://github.com/rderoock/comun), people record short samples of their language and type what was said, the way the community writes it. Each person decides whether their sample may only be used to test models or also to train them. The group's charter has to allow training at all.
2. Someone carries the group's drive, which is encrypted, to a more powerful computer at an organization the group trusts.
3. There, Aprende trains a model from the samples, scores it on samples it did not train on, and writes the model and a report back to the drive, encrypted. Nothing is uploaded and nothing is left on that computer. It does see the samples while it trains, which is why the computer has to be one the group trusts ([SECURITY.md](SECURITY.md)).
4. Back in Sala, the group looks at the scores and votes on whether to use the new model.

## What the scores mean

About one sample in five is set aside and never used for training, and every model the group compares is scored on the same set-aside samples. With few samples, a score rests on very few clips: with 20 samples, on four. The set-aside samples can include voices the model trained on, so the score shows how well it hears the people who recorded, not how it would hear someone new.

The report also counts how many of the group's own words (names, places, terms) the model heard right, and lists any letters of the group's alphabet the base model cannot write.

## Taking a sample back

Anyone can delete their sample in Sala at any time. A trained model cannot forget it, so Aprende flags every model trained on a sample that was later deleted or lost its consent. The group then trains again without it, or goes back to Meta's model.

## Translation add-ons

When the charter keeps translations, a sample can carry its Spanish or English translation, and the speaker decides whether that pair may teach the text model. With 20 pairs or more, Aprende can train a small add-on. In Sala, speakers then compare the model's translations with and without it, and the group can only propose using it after comparing at least five sentences. A few dozen sentences teach the group's words and phrasing, not the language. The comparison is how the group finds out what the add-on learned.

## What has been tested

- **Speech model.** Two runs in December 2026 on 40 clips of Western Juxtlahuaca Mixtec from Meta's public corpus, on a small cloud machine with no GPU. Letters wrong on set-aside clips went from 35% to 19% in the first run and from 66% to 17% in the second. Meta's model had already heard that corpus, so this shows the process works, not how much a group's own recordings would help. Scores this far apart on so few clips are a reason to wait for more samples before trusting any one number.
- **Translation add-on.** Tested only with a tiny stand-in model. Training the real text model has not been run yet.
- No group has used Aprende.

## For the person running the training

Once, with internet (this also downloads Meta's base model, so training needs no network):

```
scripts/install.sh --gpu        # or without --gpu: slow, but it works
```

Then, with the group's drive plugged in:

```
.venv/bin/python -m aprende check /media/drive/data
.venv/bin/python -m aprende train /media/drive/data --language jmx_Latn --hours 8
```

`check` shows what the drive holds, what the charter allows, and past models, including any trained on samples that were later withdrawn. `train` refuses if the charter does not allow training, if fewer than 10 samples have training consent, or if the computer can swap to disk (run `sudo swapoff -a` first; zram is fine). The language code is the one Sala uses for the group's language. `--layers all` and `--base omniASR_CTC_1B` train more of the model and need a GPU.

Recordings exported from Serambi (Enseña Común) go on the same drive with `scripts/serambi_drive.py <language> <drive> <export files>`; the files can also be a language pack, as a folder or a zip ([format](https://github.com/rderoock/serambi/blob/main/docs/PACK-FORMAT.md)). Only recordings whose speaker agreed to tool testing or training are copied, and only those with training consent can train.

For translation add-ons:

```
scripts/install.sh --text       # once, online: the text model (about 8 GB)
.venv/bin/python -m aprende text /media/drive/data --language jmx_Latn --into es
```

A GPU with 12 GB or more is comfortable; a Mac with Apple silicon and plenty of memory should work; a processor alone takes many hours. Technical notes are in [CONTRIBUTING.md](CONTRIBUTING.md).

Aprende is one of the [Común](https://rderoock.github.io/proyecto-comun/) tools, with [Sala](https://github.com/rderoock/comun), [Morral](https://github.com/rderoock/morral) and Enseña ([Serambi](https://github.com/rderoock/serambi), a prototype).

AGPL-3.0-or-later (see LICENSE). Uses Meta's Omnilingual ASR and fairseq2 (Apache 2.0 and MIT) and PyTorch (BSD).
