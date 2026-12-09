# TMax mixed-reward check

This experiment measures whether an unchanged Qwen3-4B terminal agent can both succeed and fail on the same development task across four independent attempts. The decision rule is fixed in advance. Proceed to a three-arm training pilot when at least four of 40 task groups contain one, two or three successes. A group with zero or four successes provides no within-group variation in a binary outcome reward.

The [three-arm pilot](PILOT.md) compares direct GRPO with two supervised initializations on the same student and verified file-processing tasks.

## What runs

* The student is the post-trained `Qwen/Qwen3-4B` checkpoint at revision `1cfa9a7208912126459214e8b04321603b3df60c`. Two A100-80GB inference workers ran in BF16. There is no teacher inference, gradient update or trained adapter in the reward check.
* The task selector designates 40 development tasks from the public TMax-15K train inventory at revision `e3ded940596cc611c9815684ba51a7e8ee0cffc9`. It checks the native archive and Parquet records, filters short structured-data tasks with self-contained inputs and one declared output, then orders eligible task IDs by a seeded hash. The serialized cohort SHA-256 is `05ce76ffb0128202c40c67fede7d2372049e2e65c0339ab4ce96dd93aa486ad0`. Reserve these tasks and related variants from future training and confirmatory testing.
* Each attempt starts with its own task files. The native initial-state tests must pass and the untouched workspace must fail the final tests. The agent uses one bash tool. A fresh verifier container checks the declared output using the original final-state pytest assertions. All assertions must pass for reward 1. The agent cannot see the verifier or a model endpoint from its container.
* Inference uses the Qwen tool template with thinking disabled, temperature 1, and the full vocabulary. Each task, attempt and turn has its own derived random seed. The limits are 16,384 context tokens, 2,048 new tokens per turn, 16,384 new tokens per episode, 64 turns, and a 15-minute action deadline. GPU kernel or batch differences can affect sampled trajectories between executions.

## Prepare tasks on the coordinator

Use Python 3.11 or later with PyArrow 23.0.1 for data preparation. The coordinator needs a Linux Docker daemon with cgroups v2. A macOS coordinator can use a local Linux Docker VM with these controls enabled. Task execution and grading use the same CPU image. Docker image builds and public artifact downloads happen before offline task execution.

```sh
python -m pip install pyarrow==23.0.1
python select_tasks.py --download --source-dir public-source --output-dir data
docker build -f env_Dockerfile -t tmax-reward-check-cpu .
CPU_IMAGE=$(docker image inspect --format '{{.Id}}' tmax-reward-check-cpu)
mkdir -p record
python env_preflight.py --tasks data/tasks.jsonl --image "$CPU_IMAGE" --output record/preflight.json
```

The common Ubuntu CPU image supplies the interpreters and utilities used by the selected tasks. Task files and tests come from the pinned TMax release. The common image and the Qwen tool wrapper are experimental choices. This is a development feasibility check on the selected tasks.

## Start inference on the GPU host

Stage the model on the GPU host. The script checks file sizes, published hashes and the shard index and prints the model directory. Set `MODEL_DIR` to that directory. Use a private, writable run directory, a locally available compatible CUDA image, its manifest digest, and idle GPU indices. The launcher uses rootless Podman, an offline checkpoint mount and one private Unix socket per worker. The GPU host needs an NVIDIA driver and a container runtime that grants access to the selected devices.

The measured GPU runtime used Python 3.12.11, PyTorch 2.13.0+cu130, Transformers 4.51.3 and GCC 12.2.0. The recorded GPU image manifest digest was `sha256:db59445ce03c651ae220750afd808d1fc8bcc9f849df6bd17779235cc201a895`. A public reconstruction recipe is included in `gpu_Dockerfile`; its dependency pins were verified against public release metadata. The experiment used the existing image. The public reconstruction still needs an independent build and GPU canary on a new host.

The launcher resolves the selected GPU UUID to its driver device minor. The worker verifies that PyTorch sees that exact UUID before loading weights. The first invocation assumed the physical index equaled the driver minor. The change from that original code is recorded in `gpu-placement-fix.patch` for provenance.

```sh
python stage_qwen.py "$MODEL_STORAGE"
mkdir -m 700 "$GPU_RUN"
bash launch_workers.sh "$GPU_RUN" "$MODEL_DIR" "$GPU_IMAGE" "$GPU_IMAGE_DIGEST" 2 3
```

When the coordinator is on a different machine, forward private Unix sockets through an authenticated OpenSSH connection. Choose a short local path to stay within the operating system's Unix socket path limit.

```sh
mkdir -p -m 700 "$SOCKETS/worker-2" "$SOCKETS/worker-3"
ssh -N -T -o ExitOnForwardFailure=yes \
  -L "$SOCKETS/worker-2/model.sock:$GPU_RUN/worker-2/model.sock" \
  -L "$SOCKETS/worker-3/model.sock:$GPU_RUN/worker-3/model.sock" "$GPU_HOST"
```

## Run and score

In a separate shell on the coordinator, use the same CPU image that passed preflight. The coordinator stores individual model generations, tool observations and native binary rewards locally. Infrastructure errors get separate records. Rerunning the command preserves scored attempts and retries unscored identities with their original seeds.

```sh
python run_check.py --root record --tasks data/tasks.jsonl \
  --sha256 05ce76ffb0128202c40c67fede7d2372049e2e65c0339ab4ce96dd93aa486ad0 \
  --image "$CPU_IMAGE" \
  --workers "$SOCKETS/worker-2/model.sock" "$SOCKETS/worker-3/model.sock" \
  --parallel-per-worker 6
python summarize.py --tasks data/tasks.jsonl --manifest data/manifest.json \
  --results record/results --output record/summary
```

The summary validates every task and attempt identity. It reports the number of groups with 0, 1, 2, 3 and 4 successes and returns a decision only after all 160 attempts have native rewards. When finished, stop the experiment's inference workers and close its SSH tunnel.

## Sources

The task records, fixtures and native tests are distributed by the Allen Institute for AI under ODC-By. The selector downloads them from the pinned upstream source. [TMax-15K dataset](https://huggingface.co/datasets/allenai/TMax-15K) · [TMax paper](https://arxiv.org/abs/2606.23321) · [ODC-By license](https://opendatacommons.org/licenses/by/1-0/)

The student weights and tokenizer are distributed by Qwen under the Apache 2.0 license. [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B)
