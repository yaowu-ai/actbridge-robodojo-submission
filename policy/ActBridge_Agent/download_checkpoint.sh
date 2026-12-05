#!/bin/bash
# The only weights ActBridge_Agent loads: SAM 3's checkpoint (facebook/sam3, sam3.pt, 3.4 GB). The planning model is
# a hosted API model (README "Model API access"). Hugging Face's facebook/sam3 is gated: with HF_TOKEN set (an
# account that accepted SAM 3's license) it downloads from there, otherwise from ModelScope's facebook/sam3 mirror.
#
# Usage: bash download_checkpoint.sh [sam3_env] [target]   (defaults: actbridge-sam3, checkpoints/sam3/sam3.pt here)
set -euo pipefail

sam3_env=${1:-actbridge-sam3}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target=${2:-${SCRIPT_DIR}/checkpoints/sam3/sam3.pt}

if [[ -s "${target}" ]]; then
    echo "[checkpoint] ${target} is already there"
    exit 0
fi
mkdir -p "$(dirname "${target}")"
tmp="$(mktemp -d "$(dirname "${target}")/.download.XXXX")"
trap 'rm -rf "${tmp}"' EXIT

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${sam3_env}"
if [[ -n "${HF_TOKEN:-}" ]]; then
    python -m pip install --quiet "huggingface_hub>=0.34"
    hf download facebook/sam3 sam3.pt --local-dir "${tmp}"
else
    python -m pip install --quiet modelscope
    modelscope download --model facebook/sam3 sam3.pt --local_dir "${tmp}"
fi
test -s "${tmp}/sam3.pt" || { echo "[checkpoint] no sam3.pt downloaded (Hugging Face: set HF_TOKEN)" >&2; exit 1; }
mv "${tmp}/sam3.pt" "${target}"
echo "[checkpoint] ${target}"
