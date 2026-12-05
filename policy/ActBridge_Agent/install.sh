#!/bin/bash
# Creates ActBridge_Agent's two conda environments:
#   <policy_env> (default actbridge-agent): Python 3.13, XPolicyLab, actbridge and this adapter, the pinned
#                versions of requirements.txt (exported from uv.lock).
#   <sam3_env>   (default actbridge-sam3): Python 3.12, CUDA torch 2.8 (cu128), SAM 3 and numpy 1.x, for the
#                segmentation service setup_eval_policy_server.sh starts. ACTBRIDGE_SKIP_SAM3=1 skips it.
# Then fetch SAM 3's checkpoint with download_checkpoint.sh.
#
# Usage: bash install.sh [policy_env] [sam3_env]
set -euo pipefail

policy_env=${1:-actbridge-agent}
sam3_env=${2:-actbridge-sam3}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# The sam3 revision and torch build our runs used.
SAM3_SOURCE="git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8"
TORCH_INDEX=https://download.pytorch.org/whl/cu128

source "$(conda info --base)/etc/profile.d/conda.sh"

echo "[install] policy env ${policy_env}"
conda env list | awk '{print $1}' | grep -qx "${policy_env}" || conda create -y -n "${policy_env}" python=3.13
conda activate "${policy_env}"
python -m pip install --upgrade pip
python -m pip install -e "${XPL_ROOT}"
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"
python -m pip install --no-deps -e "${SCRIPT_DIR}/actbridge" -e "${SCRIPT_DIR}"
python -c "import actbridge_robodojo.agent, XPolicyLab; print('[install] policy env ok')"
conda deactivate

if [[ "${ACTBRIDGE_SKIP_SAM3:-0}" == 1 ]]; then
    echo "[install] SAM 3 env skipped (ACTBRIDGE_SKIP_SAM3=1)"
    exit 0
fi

echo "[install] SAM 3 env ${sam3_env}"
conda env list | awk '{print $1}' | grep -qx "${sam3_env}" || conda create -y -n "${sam3_env}" python=3.12
conda activate "${sam3_env}"
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "${TORCH_INDEX}"
constraints="$(mktemp)"
printf '%s\n' torch==2.8.0 torchvision==0.23.0 "numpy>=1.26,<2" "opencv-python-headless<4.12" > "${constraints}"
python -m pip install -c "${constraints}" numpy pillow "sam3 @ ${SAM3_SOURCE}" einops pycocotools psutil
rm -f "${constraints}"
python -c "import sam3, torch; print('[install] SAM 3 env ok, CUDA', torch.cuda.is_available())"
conda deactivate
