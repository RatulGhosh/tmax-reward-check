#!/usr/bin/env bash
# Run one reviewed, single-process Python trainer on one idle NVIDIA GPU.
set -euo pipefail
umask 077

if (( $# < 9 )) || [[ $8 != -- ]]; then
    echo "usage: $0 NEW_RUN_DIR MODEL_DIR DATA_DIR CODE_DIR IMAGE IMAGE_DIGEST GPU_INDEX -- /code/entry.py [args...]" >&2
    exit 2
fi
parent=$(realpath "$(dirname "$1")")
run_dir="$parent/$(basename "$1")"
model=$(realpath "$2")
data=$(realpath "$3")
code=$(realpath "$4")
image=$5
digest=$6
idx=$7
shift 8
[[ $idx =~ ^[0-9]+$ && $1 == /code/*.py ]]
test -f "$model/config.json"
test -d "$data" && test -f "$code/pilot_guard.py"
test "$(podman image inspect --format '{{.Digest}}' "$image")" = "$digest"
uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
minor=$(nvidia-smi -i "$uuid" -q -x | python3 -c 'import sys,xml.etree.ElementTree as E; print(E.parse(sys.stdin).findtext("./gpu/minor_number"))')
[[ $minor =~ ^[0-9]+$ ]]
active=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
if grep -Fxq "$uuid" <<< "$active"; then
    echo "Requested GPU already has a compute process" >&2
    exit 2
fi

as_gib=${PILOT_AS_GIB:-192}
if [[ -n ${PILOT_SCRATCH_GIB:-} ]]; then
    [[ -z ${PILOT_DISK_MIB:-} && $PILOT_SCRATCH_GIB =~ ^[1-9][0-9]?$ ]]
    disk_mib=$((PILOT_SCRATCH_GIB * 1024))
else
    disk_mib=${PILOT_DISK_MIB:-49152}
fi
files=${PILOT_FILES:-16384}
cores=${PILOT_CORES:-8}
threads=${PILOT_THREADS:-128}
seconds=${PILOT_SECONDS:-7200}
for value in "$as_gib" "$disk_mib" "$files" "$cores" "$threads" "$seconds"; do
    [[ $value =~ ^[1-9][0-9]*$ ]]
done
(( as_gib <= 256 && disk_mib <= 98304 && files <= 65536 && cores <= 16 && threads <= 256 && seconds <= 28800 ))
driver=${CUDA_DRIVER_LIBRARY:-$(readlink -f /lib64/libcuda.so.1)}
mkdir -m 700 "$run_dir"
mkdir -m 700 "$run_dir/fs" "$run_dir/bin"
scratch="$run_dir/fs"
name="pilot-$(basename "$run_dir")-$$"
promoted=0
finish() {
    if podman container exists "$name"; then podman rm -f "$name" >/dev/null; fi
    if mountpoint -q "$scratch"; then fusermount3 -u "$scratch"; fi
    if (( promoted )) && ! mountpoint -q "$scratch"; then
        unlink "$image_file"
    fi
}
trap finish EXIT
trap 'exit 130' INT TERM
disk_bytes=$((disk_mib * 1024 * 1024))
image_file="$run_dir/scratch.ext4"
truncate -s "$disk_bytes" "$image_file"
# Leave room for the per-block-group rounding mke2fs applies to its inode goal.
mke2fs -q -F -t ext4 -b 4096 -O '^has_journal' -N "$((files / 2))" -m 0 "$image_file"
if ! command -v fusermount >/dev/null; then
    ln -s "$(command -v fusermount3)" "$run_dir/bin/fusermount"
fi
PATH="$run_dir/bin:$PATH" fuse2fs -o fakeroot "$image_file" "$scratch"
mountpoint -q "$scratch"
test "$(findmnt -n -o FSTYPE --target "$scratch")" = fuse.ext4
mkdir -m 700 "$scratch/tmp" "$scratch/cache" "$scratch/output"
printf 'started UTC: %s\n' "$(date -u +%FT%TZ)"
# The supervisor alone writes the host log. Keep its first 32 MiB, draining any
# further output without filling the host filesystem.
podman run --name "$name" --timeout "$seconds" --pull=never --network=none \
    --read-only --read-only-tmpfs=false --log-driver=none --user=0:0 --ipc=private \
    --cap-drop=all --security-opt=no-new-privileges --security-opt=label=disable \
    --ulimit nofile=512:512 --ulimit "fsize=$disk_bytes:$disk_bytes" --shm-size=16m \
    --env "CUDA_VISIBLE_DEVICES=$uuid" --env "EXPECTED_GPU_UUID=$uuid" \
    --env "PILOT_AS_BYTES=$((as_gib * 1024 * 1024 * 1024))" \
    --env "PILOT_CPU_SECONDS=$((cores * seconds))" --env "PILOT_CPU_CORES=$cores" \
    --env "PILOT_MAX_THREADS=$threads" --env "PILOT_DISK_BYTES=$disk_bytes" --env "PILOT_MAX_FILES=$files" \
    --env HOME=/scratch --env TMPDIR=/scratch/tmp --env HF_HOME=/scratch/cache/hf \
    --env XDG_CACHE_HOME=/scratch/cache --env TRITON_CACHE_DIR=/scratch/cache/triton \
    --env TORCHINDUCTOR_CACHE_DIR=/scratch/cache/inductor --env CUDA_CACHE_PATH=/scratch/cache/cuda \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 \
    --env TORCH_DISABLE_NATIVE_JIT=1 \
    --env TOKENIZERS_PARALLELISM=false --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env TRITON_LIBCUDA_PATH=/usr/local/lib \
    --env LD_LIBRARY_PATH=/usr/local/lib \
    --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools --device="/dev/nvidia$minor" \
    --mount "type=bind,src=$driver,dst=/usr/local/lib/libcuda.so.1,ro=true" \
    --mount "type=bind,src=$driver,dst=/usr/local/lib/libcuda.so,ro=true" \
    --mount "type=bind,src=$model,dst=/model,ro=true" --mount "type=bind,src=$data,dst=/data,ro=true" \
    --mount "type=bind,src=$code,dst=/code,ro=true" --mount "type=bind,src=$scratch,dst=/scratch,rw=true" \
    --workdir /scratch "$image" python -I -B -u /code/pilot_guard.py "$@" 2>&1 \
    | python3 -c 'import sys; dst=open(sys.argv[1],"xb"); left=32<<20
for chunk in iter(lambda:sys.stdin.buffer.read1(65536),b""):
    if left:
        data=chunk[:left];dst.write(data);dst.flush();left-=len(data)
dst.close()' "$run_dir/run.log"

# The learner has exited. Its private filesystem contains untrusted outputs.
# Promote only regular, singly-linked files and directories after checking all entries.
python3 - "$scratch" "$run_dir/artifacts" "$disk_bytes" "$files" <<'EXPORT'
import os, shutil, stat, sys
from pathlib import Path
root = Path(sys.argv[1])
out = root / "output"
destination = Path(sys.argv[2])
max_bytes, max_files = map(int, sys.argv[3:])
if not stat.S_ISDIR(out.lstat().st_mode) or out.stat().st_dev != root.stat().st_dev:
    raise ValueError("Unsafe output directory")
paths = []
total = 0
for base, dirs, files in os.walk(out, followlinks=False):
    for name in dirs + files:
        path = Path(base) / name
        entry = path.lstat()
        if entry.st_dev != root.stat().st_dev or not (stat.S_ISDIR(entry.st_mode) or
                (stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1)):
            raise ValueError("Output has unsupported directory entry")
        total += entry.st_size if stat.S_ISREG(entry.st_mode) else 0
        paths.append((path, stat.S_ISDIR(entry.st_mode)))
        if len(paths) > max_files or total > max_bytes:
            raise ValueError("Output exceeds budget")
if not any(not directory for _, directory in paths):
    raise ValueError("Training process produced no files")
destination.mkdir(mode=0o700)
for path, directory in paths:
    target = destination / path.relative_to(out)
    if directory:
        target.mkdir(mode=0o700)
    else:
        shutil.copyfile(path, target)
        target.chmod(0o400)
print("Promoted bytes:", total)
EXPORT
promoted=1
