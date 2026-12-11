#!/usr/bin/env bash
# Set up Aprende on the machine that trains. Run once, online.
#
#   scripts/install.sh                 CPU (slow; fine for testing, a night for small sets)
#   scripts/install.sh --gpu           NVIDIA GPU with a recent driver (CUDA 12.8 builds)
#   COMUN_SOURCE=../comun scripts/install.sh   use a local copy of Sala instead of the pinned commit
#
# Everything goes in .venv here. Training data never touches this machine's disk; the base model
# (public, from Meta) is downloaded now and cached in ~/.cache/fairseq2, so training needs no network.
# Other base models (--base omniASR_CTC_1B) download on first use.

set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
# Sala at a tested commit.
COMUN_SOURCE="${COMUN_SOURCE:-git+https://github.com/rderoock/comun@d146278088e88a0e87bbbc896b7a2308e06911a8}"
OMNI_SOURCE="https://github.com/facebookresearch/omnilingual-asr/archive/81f51e224ce9e74b02cc2a3eaf21b2d91d743455.tar.gz"
GPU=0
for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

python3 -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' ||
  { echo "fairseq2 needs Python 3.10 to 3.12 (Ubuntu 24.04 has 3.12)." >&2; exit 1; }
python3 -m venv "$HERE/.venv"
PIP="$HERE/.venv/bin/python -m pip"
$PIP install --quiet --upgrade pip
$PIP install --quiet "$COMUN_SOURCE"
if [ "$GPU" = 1 ]; then
  # PyPI's torch 2.8.0 and fairseq2n 0.6 are the CUDA builds.
  $PIP install --quiet torch==2.8.0 torchaudio==2.8.0 "fairseq2n==0.6.*"
else
  $PIP install --quiet torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
  $PIP install --quiet "fairseq2n==0.6.*" --no-deps --index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cpu
fi
# fairseq2 needs numpy<2; pyarrow>=21 needs numpy>=2.
$PIP install --quiet "omnilingual-asr @ $OMNI_SOURCE" "pyarrow>=20,<21"
$PIP install --quiet -e "$HERE"
echo "Downloading the base model (about 1.2 GB) so training can run with the network off."
"$HERE/.venv/bin/python" -c "from aprende.model import load; load('omniASR_CTC_300M')"
echo "Ready: $HERE/.venv/bin/python -m aprende check /path/to/drive/data"
