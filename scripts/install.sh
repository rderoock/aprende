#!/usr/bin/env bash
# Set up Aprende on the machine that trains. Run once, online.
#
#   scripts/install.sh                 CPU (slow; fine for testing, a night for small sets)
#   scripts/install.sh --gpu           NVIDIA GPU with a recent driver (CUDA 12.8 builds)
#   scripts/install.sh --text          also set up translation add-ons: downloads the text model (about 8 GB)
#                                      and llama.cpp's converter. Works on a Mac with Apple silicon too.
#   COMUN_SOURCE=../comun scripts/install.sh   use a local copy of Sala instead of the pinned commit
#
# Everything goes in .venv here. Training data never touches this machine's disk; the base model
# (public, from Meta) is downloaded now and cached in ~/.cache/fairseq2, so training needs no network.
# Other base models (--base omniASR_CTC_1B) download on first use.

set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
# Sala at a tested commit.
COMUN_SOURCE="${COMUN_SOURCE:-git+https://github.com/rderoock/comun@dd50c52455f0f9f2e6d9a0e5a80d9e2bcb08079a}"
OMNI_SOURCE="https://github.com/facebookresearch/omnilingual-asr/archive/81f51e224ce9e74b02cc2a3eaf21b2d91d743455.tar.gz"
# The same llama.cpp as Sala's installer, so an add-on is converted for the llama-server that will load it.
LLAMA_TAG="b13133"
LLAMA_COMMIT="6a7b0a01df6f28d5784e9dfcc6c2cadac60a0839"
TEXT_BASE="Qwen/Qwen3-4B"
GPU=0
TEXT=0
for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    --text) TEXT=1 ;;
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
if [ "$TEXT" = 1 ]; then
  $PIP install --quiet "peft>=0.15" "transformers>=4.56" sentencepiece protobuf safetensors huggingface_hub pyyaml tqdm
  if [ ! -f "$HERE/llama.cpp/convert_lora_to_gguf.py" ]; then
    rm -rf "$HERE/llama.cpp"
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$HERE/llama.cpp"
    [ "$(git -C "$HERE/llama.cpp" rev-parse HEAD)" = "$LLAMA_COMMIT" ] || { echo "llama.cpp $LLAMA_TAG is not the expected commit." >&2; exit 1; }
  fi
  echo "Downloading the text model $TEXT_BASE (about 8 GB) so training can run with the network off."
  "$HERE/.venv/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('$TEXT_BASE')"
  echo "Ready for add-ons: $HERE/.venv/bin/python -m aprende text /path/to/drive/data --language jmx_Latn"
fi
echo "Ready: $HERE/.venv/bin/python -m aprende check /path/to/drive/data"
