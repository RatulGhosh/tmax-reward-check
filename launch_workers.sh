#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 5 )); then
    echo "Usage: $0 PRIVATE_RUN_DIR MODEL_DIR LOCAL_IMAGE IMAGE_DIGEST GPU_INDEX..." >&2
    exit 2
fi
run_dir=$(realpath "$1")
model_dir=$(realpath "$2")
image_ref=$3
expected_digest=$4
shift 4
code=$(realpath "$(dirname "$0")/qwen_worker.py")
name_prefix=${WORKER_NAME_PREFIX:-tmax-$(basename "$run_dir")}
driver_library=${CUDA_DRIVER_LIBRARY:-$(readlink -f /lib64/libcuda.so.1)}
wall_time=${WORKER_WALL_TIME:-6h}
test -O "$run_dir" && test "$(stat -c %a "$run_dir")" = 700
test -f "$model_dir/model.safetensors.index.json" || test -f "$model_dir/model.safetensors"
test "$(podman image inspect --format '{{.Digest}}' "$image_ref")" = "$expected_digest"
pilot_flags=()
if [[ ${TMAX_PILOT_TOKENS:-0} == 1 ]]; then
    trainer=$(realpath "$(dirname "$0")/pilot_train.py")
    pilot_flags+=(--env TMAX_PILOT_TOKENS=1 --mount "type=bind,src=$trainer,dst=/worker/pilot_train.py,ro=true")
fi

for idx in "$@"; do
    [[ $idx =~ ^[0-9]+$ ]]
    uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
    minor=$(nvidia-smi -i "$uuid" -q -x | python3 -c 'import sys,xml.etree.ElementTree as E; print(E.parse(sys.stdin).findtext("./gpu/minor_number"))')
    [[ $minor =~ ^[0-9]+$ ]]
    compute_uuids=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    if grep -Fxq "$uuid" <<< "$compute_uuids"; then
        echo "GPU $idx already has compute processes" >&2
        exit 2
    fi
    socket_dir="$run_dir/worker-$idx"
    mkdir -p -m 700 "$socket_dir"
    test -O "$socket_dir" && test "$(stat -c %a "$socket_dir")" = 700
    podman run --detach --pull=never --network=none --read-only \
        --user=0:0 --ipc=private --cap-drop=all \
        --security-opt=no-new-privileges --security-opt=label=disable \
        --pids-limit=160 --ulimit nofile=512:512 --ulimit fsize=1048576:1048576 \
        --shm-size=144m --tmpfs /tmp:rw,exec,nodev,nosuid,size=1024m \
        --name "${name_prefix}-$idx" \
        --env LD_LIBRARY_PATH=/usr/local/lib --env HF_HUB_OFFLINE=1 \
        --env TRANSFORMERS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false \
        --env "CUDA_VISIBLE_DEVICES=$uuid" --env "EXPECTED_GPU_UUID=$uuid" \
        --env OMP_NUM_THREADS=2 --env PYTHONDONTWRITEBYTECODE=1 \
        --env HOME=/tmp --env TMPDIR=/tmp --env HF_HOME=/tmp/.hf \
        --env XDG_CACHE_HOME=/tmp/.cache --env TRITON_CACHE_DIR=/tmp/triton \
        --env TRITON_LIBCUDA_PATH=/usr/local/lib \
        --env TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor --env CUDA_CACHE_PATH=/tmp/cuda \
        --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools \
        --device="/dev/nvidia$minor" \
        --mount "type=bind,src=$driver_library,dst=/usr/local/lib/libcuda.so.1,ro=true" \
        --mount "type=bind,src=$driver_library,dst=/usr/local/lib/libcuda.so,ro=true" \
        --mount "type=bind,src=$model_dir,dst=/model,ro=true" \
        --mount "type=bind,src=$code,dst=/worker/qwen_worker.py,ro=true" \
        --mount "type=bind,src=$socket_dir,dst=/ipc,rw=true" \
        "${pilot_flags[@]}" "$image_ref" /usr/bin/timeout --kill-after=15s "$wall_time" python -u /worker/qwen_worker.py
done
