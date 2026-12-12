#!/usr/bin/env bash
# Set up the environment and download the models.
#   ./setup.sh         CPU-only PyTorch (smaller download)
#   ./setup.sh --gpu   PyTorch with CUDA, for an NVIDIA card (needs a recent NVIDIA driver)
set -euo pipefail
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/.venvs/photorepair}"
uv venv "$VENV" --python 3.12 -q --allow-existing
if [ "${1:-}" = "--gpu" ]; then
    # the default PyPI build of torch for Linux includes CUDA; --reinstall replaces a CPU build if one is there
    VIRTUAL_ENV="$VENV" uv pip install -q --reinstall-package torch torch
    "$VENV/bin/python" -c "import torch; print('CUDA available:', torch.cuda.is_available(), '-', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'check the NVIDIA driver (nvidia-smi)')"
else
    VIRTUAL_ENV="$VENV" uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi
VIRTUAL_ENV="$VENV" uv pip install -q -r requirements.txt
mkdir -p models
dl() { [ -s "models/$(basename "$1")" ] || curl -fL --progress-bar -o "models/$(basename "$1")" "$1"; }
dl https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
dl https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth
dl https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth
dl https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
# Microsoft BOPBTL scratch detector: fetch only the needed file (~450 MB) from the 2 GB archive
[ -s models/bopbtl_scratch_detection.pt ] || { "$VENV/bin/python" -I tools/rangezip.py https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip checkpoints/detection/FT_Epoch_latest.pt models/bopbtl_scratch_detection.pt; }
dl https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_modelscope.pth
dl https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_artistic.pth
echo "Done. Run: ./restore.sh Job/In/024.jpg"
