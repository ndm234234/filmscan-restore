#!/usr/bin/env bash
# One-time setup: Python environment, dependencies and model weights.
#
#   ./setup.sh                 CPU-only PyTorch (smaller download)
#   ./setup.sh --gpu           PyTorch with CUDA, for an NVIDIA card (needs a recent NVIDIA driver)
#   ./setup.sh --skip-models   install the environment only, do not download the weights
#   ./setup.sh --test-models   only the two models the tests need (scratch and face detectors)
#
# Safe to run again: finished downloads are kept, interrupted ones are restarted,
# and every model file is checked against its SHA-256.
# The environment goes to ~/.venvs/photorepair (override with VENV=/some/path).
set -euo pipefail
cd "$(dirname "$0")"

GPU=0
MODELS=1
for arg in "$@"; do
    case "$arg" in
        --gpu) GPU=1 ;;
        --skip-models) MODELS=0 ;;
        --test-models) MODELS=test ;;
        -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (see ./setup.sh --help)" >&2; exit 2 ;;
    esac
done

VENV="${VENV:-$HOME/.venvs/photorepair}"

# --- prerequisites --------------------------------------------------------
if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required. On Ubuntu/Debian: sudo apt install curl" >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv (Python package manager) into ~/.local/bin ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# --- Python environment ---------------------------------------------------
# uv downloads Python 3.12 itself if the system does not have it.
echo "Python environment: $VENV"
uv venv "$VENV" --python 3.12 -q --allow-existing
pip_install() { VIRTUAL_ENV="$VENV" uv pip install -q "$@"; }

# torch and torchvision are pinned in requirements.txt; take the same versions from the
# right index: the CPU-only build, or the default PyPI build, which includes CUDA on Linux.
TORCH_PINS=$(grep -E '^(torch|torchvision)==' requirements.txt)
if [ "$GPU" = 1 ]; then
    pip_install --reinstall-package torch --reinstall-package torchvision $TORCH_PINS
else
    pip_install $TORCH_PINS --index-url https://download.pytorch.org/whl/cpu
fi
pip_install -r requirements.txt
"$VENV/bin/python" -c "import torch; c = torch.cuda.is_available(); print('PyTorch', torch.__version__, '- CUDA available:', c, '-', torch.cuda.get_device_name(0) if c else 'CPU only')"
if [ "$GPU" = 1 ] && ! "$VENV/bin/python" -c "import torch, sys; sys.exit(not torch.cuda.is_available())"; then
    echo "WARNING: CUDA is not available. Check the NVIDIA driver (nvidia-smi); see GPU.md." >&2
fi

# --- model weights (~2.8 GB) ----------------------------------------------
if [ "$MODELS" = 0 ]; then
    echo "Done (models skipped). Run ./setup.sh again without --skip-models to download them."
    exit 0
fi
mkdir -p models

verify() {  # verify FILE SHA256: 0 if the file exists and matches
    [ -s "$1" ] && echo "$2  $1" | sha256sum --quiet -c - >/dev/null 2>&1
}

# fetch NAME SHA256 COMMAND...: run COMMAND with the target path appended, into a temp file,
# and move it into place only when the checksum matches.
fetch() {
    local name="$1" sum="$2"; shift 2
    local dst="models/$name"
    case "$MODELS:$name" in
        test:bopbtl_scratch_detection.pt|test:face_detection_yunet_*|1:*) ;;
        *) return ;;
    esac
    if verify "$dst" "$sum"; then echo "  ok  $name"; return; fi
    echo "  get $name"
    rm -f "$dst" "$dst.part"
    "$@" "$dst.part"
    if ! verify "$dst.part" "$sum"; then
        rm -f "$dst.part"
        echo "Checksum mismatch for $name: the download is damaged or the file has changed upstream." >&2
        exit 1
    fi
    mv "$dst.part" "$dst"
}
dl() { curl -fL --retry 3 --progress-bar "$1" -o "$2"; }

echo "Model weights:"
fetch big-lama.pt 344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9 \
    dl https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
fetch scunet_color_real_psnr.pth fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e \
    dl https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth
fetch codeformer.pth 1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7 \
    dl https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth
fetch face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
    dl https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
# Microsoft BOPBTL scratch detector: only the needed file (~450 MB) is read from the 2 GB archive
fetch bopbtl_scratch_detection.pt b2d7ab04e9b3885c6b1991bb7a0b823129dd6e3ac078a9fd059ebd2a7ba59a95 \
    "$VENV/bin/python" -I tools/rangezip.py \
    https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip \
    checkpoints/detection/FT_Epoch_latest.pt
fetch ddcolor_modelscope.pth 17c460d7e55b32a598370621d77173be59e03c24b0823f06821db23a50c263ce \
    dl https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_modelscope.pth
fetch ddcolor_artistic.pth a591ee5beedad36de703d8977e92d0c30c1eedc6453fd1b300f3b460842a23a9 \
    dl https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_artistic.pth

echo "Done. Put scans into Job/In/ and run: ./restore.sh"
