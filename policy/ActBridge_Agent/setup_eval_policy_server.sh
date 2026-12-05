#!/bin/bash
# Policy-side server for ActBridge_Agent: demo_policy's script, plus the SAM 3 segmentation service the agent's
# `robo.locate` / `robo.segment` use. SAM 3 runs in its own environment (Python 3.12, numpy 1, CUDA torch) and
# answers over local HTTP; it is started here and stopped with the policy server. To use a SAM 3 service that
# is already running, set ACTBRIDGE_SEGMENTER=http://<host>:<port>. With EVAL_ENV_TYPE=debug no service starts
# (the adapter makes no model call then).
#
# Environment: ACTBRIDGE_API_BASE_URL and ACTBRIDGE_API_KEY (the model endpoint, required outside debug),
# ACTBRIDGE_SAM3_ENV (conda env of the service, default actbridge-sam3), ACTBRIDGE_SAM3_CHECKPOINT (default
# checkpoints/sam3/sam3.pt in this directory).
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

source "$(conda info --base)/etc/profile.d/conda.sh"

SAM3_PID=""
SERVER_PID=""
cleanup() {
    if [[ -n "${SERVER_PID}" ]]; then kill "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true; fi
    if [[ -n "${SAM3_PID}" ]]; then kill "${SAM3_PID}" 2>/dev/null || true; wait "${SAM3_PID}" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT

if [[ "${EVAL_ENV_TYPE:-}" != "debug" && -z "${ACTBRIDGE_SEGMENTER:-}" ]]; then
    sam3_env="${ACTBRIDGE_SAM3_ENV:-actbridge-sam3}"
    sam3_checkpoint="${ACTBRIDGE_SAM3_CHECKPOINT:-${SCRIPT_DIR}/checkpoints/sam3/sam3.pt}"
    if [[ ! -s "${sam3_checkpoint}" ]]; then
        echo "[SERVER] SAM 3 checkpoint not found at ${sam3_checkpoint}: run download_checkpoint.sh" >&2
        exit 1
    fi
    sam3_port=$(bash "${UTILS_DIR}/get_free_port.sh")
    sam3_log="${SCRIPT_DIR}/runs/sam3_${sam3_port}.log"
    mkdir -p "${SCRIPT_DIR}/runs"
    echo "[SERVER] starting SAM 3 on 127.0.0.1:${sam3_port} (env ${sam3_env}, log ${sam3_log})"
    conda activate "${sam3_env}"
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" python "${SCRIPT_DIR}/actbridge/src/actbridge/perception/sam3_masks.py" \
        --host 127.0.0.1 --port "${sam3_port}" --checkpoint "${sam3_checkpoint}" > "${sam3_log}" 2>&1 &
    SAM3_PID=$!
    conda deactivate
    # Loading the checkpoint takes a minute or two; eval.sh waits for the policy server, which starts after it.
    bash "${UTILS_DIR}/wait_for_policy_server.sh" 127.0.0.1 "${sam3_port}" "${SAM3_PID}" "SAM 3 service" 900
    export ACTBRIDGE_SEGMENTER="http://127.0.0.1:${sam3_port}"
fi

conda activate "${policy_conda_env}"

env \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    python "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}" &
SERVER_PID=$!
wait "${SERVER_PID}"
