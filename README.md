# Aprende Común

[Español](LEEME.md)

Aprende Común trains a group's own speech model on recordings the group keeps, and a translation add-on for the text model from the translations people record with them. It is the second tool of Común, after [Sala Común](https://github.com/rderoock/comun) for meetings. The third is [Morral Común](https://github.com/rderoock/morral), an offline assistant on Tails. A fourth, Enseña Común, is an early prototype: [Serambi](https://github.com/rderoock/serambi).

The recordings are Sala's language samples: short clips with what was said, typed the community's way, saved encrypted on the group's drive. Each person agrees to their sample being used to test models, and can also agree to it being used for training. The group's charter has to allow training at all.

Someone carries the drive to a computer with more power, such as a desktop with a GPU at an organization the group trusts. There Aprende unlocks the drive with the group's passphrase, reads the samples into memory, fine-tunes Meta's Omnilingual speech model, scores it on samples it did not train on, and writes the trained model and a report back to the drive, encrypted. Nothing is uploaded and nothing else is written to that computer, but it does see the samples in memory while it trains, so the group has to trust it (see [SECURITY.md](SECURITY.md)). Back in Sala, the group compares the scores and decides whether to use the model.

## Use

Once, with internet, on the computer that trains. This also downloads Meta's base model, so training itself needs no network:

```
scripts/install.sh --gpu        # or without --gpu: slow, but works
```

Then, with the drive plugged in:

```
.venv/bin/python -m aprende check /media/drive/data
.venv/bin/python -m aprende train /media/drive/data --language jmx_Latn --hours 8
```

`check` shows what the drive holds, what the charter allows, and past models. `train` refuses if the charter does not allow training, if fewer than 10 samples have training consent, or if the computer swaps to disk (`sudo swapoff -a` first; zram is fine).

By default it trains the top 8 layers of `omniASR_CTC_300M`. `--layers all` and `--base omniASR_CTC_1B` need a GPU.

## How a model is scored

About one sample in five is never used for training. A hash of each sample's id picks most of them, and any sample an earlier model was scored on stays out as well, so every model the group compares is scored on the same samples plus new ones. A model is never scored on what it trained on. With 20 samples, though, the score rests on four. Sala doesn't record who is speaking, so the held-out samples can include voices the model trained on: the score measures how well it hears the people who recorded, and how it would hear someone new is untested.

Besides letters wrong, the report counts how many of the group's own words (the charter's word list of names, places and terms) the model heard right. A model can get fewer letters wrong overall and still miss those. The report also lists any letters the base model has no way to write; they are left out of training and count as errors, so the group can see what its alphabet loses.

## Withdrawing a sample

A person can have their sample deleted in Sala at any time. A trained model can't forget it, so `check` lists every model trained on a sample that has since been deleted or lost its consent. The group trains again without it and votes in Sala to switch, or goes back to Meta's model.

## Translation add-ons

The same drive can also teach the text model the group's language. With the charter's `translations` rule on, a sample carries its Spanish or English translation, and the speaker decides whether the pair may teach the text model. Then:

```
scripts/install.sh --text       # once, online: the text model (about 8 GB) and llama.cpp's converter
.venv/bin/python -m aprende text /media/drive/data --language jmx_Latn --into es
```

`text` trains an add-on (a LoRA, a few tens of megabytes) on the pairs in both directions, using the same prompt Sala's workshop sends. It needs at least 20 pairs and refuses if the charter doesn't keep translations or the computer swaps to disk. A GPU with 12 GB or more is the comfortable way; a Mac with Apple silicon and plenty of memory should also work, and a CPU alone takes many hours. About one pair in five is held out, picked by a hash of its id and kept out by every later add-on, and the add-on is converted to the GGUF file Sala's llama-server loads and saved encrypted in `addons/` on the drive.

The score `text` prints is a rough letter-overlap measure (chrF) on held-out pairs, run on the full-size model. Sala runs a smaller version, so the score is only a hint. In Sala, speakers compare the model's translations with and without the add-on on those same sentences, and the group can propose using it only after five comparisons. A pair that is deleted or loses its consent after training marks the add-on in `check` and in Sala; it can't forget the pair, so the group trains again without it.

A few dozen sentences teach the group's words and phrasing. They don't teach the language, and the comparison in Sala is how the group finds out what the add-on learned. The tests train a tiny stand-in model and convert the result with llama.cpp's real converter; a real llama-server then confirms the add-on is off by default and on for a single request. Training the 4B model itself has not been run yet.

## Status

Early prototype. The tests (`python -m pytest tests/`) train a tiny stand-in model on every change. A manual job fine-tunes the real model on Meta's public corpus to check the pipeline end to end; the base model has already heard that corpus, so the job only shows that the pipeline runs. How much a group's own recordings help can only be measured on them.

First run (December 2026), Western Juxtlahuaca Mixtec, 40 clips from the corpus: 32 trained on (15 minutes of speech), 8 held out. Two passes over the top 4 layers took 22 minutes on a 2-core cloud machine with no GPU. Letters wrong on the held-out clips went from 35% to 19%, and the model reloaded from the encrypted drive heard all 8 the same way. A second run, on a different split and with the network switched off, went from 66% to 17% on 11 held-out clips. Scores this far apart on so few clips are a reason to wait for more samples before trusting any one number.

In Sala, the facilitator page lists the drive's models with their scores. Using one is a rule change the group votes on; Sala then loads it over Meta's model for meetings in that language.

AGPL-3.0-or-later (see LICENSE). Uses Meta's Omnilingual ASR and fairseq2 (Apache 2.0 and MIT) and PyTorch (BSD).
