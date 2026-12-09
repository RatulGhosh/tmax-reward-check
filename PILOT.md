# Three-arm Qwen3-4B pilot

This single-seed pilot asks whether two ways of learning from the same successful demonstrations produce a different starting point for online learning. All arms start from the same pinned Qwen3-4B snapshot. T0 goes directly to full-parameter GRPO. T1 first updates the seven attention and MLP projections in BF16. T2 trains rank-64 LoRA on those same projections, then merges the adapter. Both SFT arms take one pass over identical assistant targets in identical order. All three enter RL with a fresh optimizer.

## Prepare the data

Prepare the frozen 40-task development cohort as described in the [reward-check instructions](README.md). Use the public source revisions and filenames in `pilot_data.py`. The three extra source files are the SFT success split, the SFT environment table and its native task archive. Save them in one directory using the cache filenames listed in `SOURCES`. The selector verifies their checksums and matches each teacher action, tool observation and successful grading record to its native episode. Teacher reasoning is excluded. The selector also verifies each of the eight fresh RL fixtures and native tests against the reviewed inventory.

```sh
python pilot_data.py --rl-source public-source --sft-source sft-source \
  --development data/tasks.jsonl --output pilot-data
python env_preflight.py --tasks pilot-data/rl.jsonl --image "$CPU_IMAGE" \
  --output rl-preflight.json
SFT_SHA=$(python -c 'import json; print(json.load(open("pilot-data/manifest.json"))["sft_sha256"])')
python pilot_encode.py --model "$MODEL_DIR" --examples pilot-data/sft.jsonl \
  --sha256 "$SFT_SHA" --output encoded-sft.jsonl
```

The experiment uses 256 distinct verifier-confirmed Qwen3.6-27B trajectories. Only assistant action tokens and the assistant end-of-turn token contribute to SFT. Tool observations remain visible as context. The encoder reports any actions that exceed the 16,384-token context. For both treatments, pass the same encoded file to the trainer. Record its SHA-256.

## Train the supervised initializations

The training launcher uses one idle A100-80GB, rootless Podman, a digest-pinned local CUDA image, and a bounded ext4 filesystem mounted with `fuse2fs`. It exposes read-only model, source and input directories. Use a separate new run directory for each stage, and put only the current stage's inputs in its data directory. The launcher promotes completed files from `/scratch/output` into the run's `artifacts` directory. Allow enough space for both the active scratch image and the exported checkpoint. Full-parameter GRPO stores FP32 master weights and Adam moments.

```sh
# On the GPU host. DATA_DIR contains encoded-sft.jsonl.
PILOT_SECONDS=28800 PILOT_SCRATCH_GIB=80 bash pilot_launch.sh \
  "$T1_RUN" "$MODEL_DIR" "$DATA_DIR" "$CODE_DIR" "$GPU_IMAGE" "$GPU_IMAGE_DIGEST" "$DENSE_GPU" -- \
  /code/pilot_train.py sft --model /model --examples /data/encoded-sft.jsonl \
  --method dense --seed 17 --lr 3e-6 --output /scratch/output/checkpoint
PILOT_SECONDS=28800 PILOT_SCRATCH_GIB=80 bash pilot_launch.sh \
  "$T2_RUN" "$MODEL_DIR" "$DATA_DIR" "$CODE_DIR" "$GPU_IMAGE" "$GPU_IMAGE_DIGEST" "$LORA_GPU" -- \
  /code/pilot_train.py sft --model /model --examples /data/encoded-sft.jsonl \
  --method lora --seed 17 --lr 3e-5 --output /scratch/output/checkpoint
```

## Collect and score live attempts

For each arm, serve its current checkpoint using `TMAX_PILOT_TOKENS=1 bash launch_workers.sh` and the private Unix-socket forwarding procedure in the README. In the same environment as the worker, `python pilot_train.py identity --model "$CHECKPOINT"` reports the policy and tokenizer digests. The collector checks these against each generation and retains the exact sampled token IDs, including any sampled EOS. Every episode has a new offline task workspace and a separate native verifier. Supply the content-addressed CPU image and the forwarded socket paths.

```sh
python pilot_collect.py --mode development --tasks data/tasks.jsonl \
  --tasks-sha256 05ce76ffb0128202c40c67fede7d2372049e2e65c0339ab4ce96dd93aa486ad0 \
  --policy-id "$POLICY_ID" --tokenizer-id "$TOKENIZER_ID" --paired-seed 17 \
  --root "$ARM_PRE" --image "$CPU_IMAGE" --workers "$SOCKET_A" "$SOCKET_B" \
  --parallel-per-worker 6
python pilot_report.py --pre T0-pre/summary.json T1-pre/summary.json T2-pre/summary.json
```

The pilot checks four sampled attempts on each of the same 40 development tasks per initialization. Each initialization must produce at least four mixed groups and project at least 20 two-group batches per four million generated tokens. Stop the common comparison if an initialization fails. Development scores support a feasibility decision. The confirmatory test set stays sealed.

## Update each arm on fresh samples

Visit the eight audited RL tasks once in four two-task batches. Each task gets four fresh attempts from the arm's **current** policy. Use the same batch order and seeds across arms. Collect batch 0 for each eligible arm, train once, then serve the resulting checkpoint to collect batch 1. Continue through batch 3. The trainer skips updates for all-uniform batches, records consumed group IDs, and carries optimizer state from one RL checkpoint to the next.

```sh
RL_SHA=$(python -c 'import json; print(json.load(open("pilot-data/manifest.json"))["rl_sha256"])')
python pilot_collect.py --mode train --tasks pilot-data/rl.jsonl --tasks-sha256 "$RL_SHA" \
  --batch "$BATCH" --policy-id "$POLICY_ID" --tokenizer-id "$TOKENIZER_ID" --paired-seed 17 \
  --root "$ARM_BATCH" --image "$CPU_IMAGE" --workers "$SOCKET_A" "$SOCKET_B"
# Stage that batch's groups.jsonl in BATCH_DATA on the GPU host.
PILOT_SCRATCH_GIB=80 bash pilot_launch.sh "$UPDATE_RUN" "$CHECKPOINT" "$BATCH_DATA" \
  "$CODE_DIR" "$GPU_IMAGE" "$GPU_IMAGE_DIGEST" "$IDLE_GPU" -- \
  /code/pilot_train.py grpo --model /model --groups /data/groups.jsonl --seed 17 \
  --lr 1e-6 --output /scratch/output/checkpoint
```

After the last batch, rerun the development evaluation on each final checkpoint with the original paired seed and a new output directory. Pass the three final summaries to `pilot_report.py --pre ... --post ...` in T0, T1, T2 order. Report actual optimizer steps, successes, task-level differences and GPU-hours alongside the matched budget. A single seed and eight training tasks can establish whether the training path works and how much it costs.

## Resume the fixed pilot

Use the manual commands above for a standalone reproduction. The resumable driver adopts an existing T0 pre-evaluation and two already-launched SFT jobs. It expects the frozen contracts under `record/`, the frozen `data/rl.jsonl`, `data/sft.jsonl`, `encoded/sft.jsonl`, and the original collection receipt under `T0-pre/` in the pilot run directory.

Keep each configuration JSON file private (mode 0600), and use owner-only control directories (0700). Stage `pilot_host.py` and the reviewed inference and training source on the GPU host. Create three configurations. In the host configuration, set `deadline_epoch` to the Unix timestamp for the original run deadline, 48 hours after the contract start. The host bounds every new job by the time remaining.

| Configuration | Fields |
|---|---|
| Coordinator, on the machine running task containers | `run_root`, `development_tasks` (the frozen 40-task JSONL), `remote_config` (local transport JSON), `existing_t0_pid` (integer collector PID), and `cpu_image` (the content-addressed verifier image in the T0 receipt). Relative paths resolve against this JSON file. |
| Local SSH transport | `ssh_host` is the managed SSH alias. `control_socket` and the two `sockets` use absolute paths in the same private local directory. `remote_sockets` lists the corresponding two remote worker sockets in order. Set `remote_helper` and `remote_config` to the absolute host paths of the host helper and its JSON file. Set `tape_root` to the absolute local pilot directory and `rl_task_ids` to the eight task IDs in frozen inventory order. `remote_python` optionally selects the host interpreter. |
| GPU host | Set `base` to the pinned T0 snapshot, `base_identity` to its two digests from `pilot_train.py identity`, and `sft_runs` to a map from `T1` and `T2` to their original supervisor run directories. Each needs a sibling `<run-name>.exit` receipt and a promoted `artifacts/checkpoint/`. Set `sft_sha256` to the encoded tape digest and `root` to the private controller directory for RL runs. Set `batches` to 4. Supply the pinned `image` and `image_digest`, `trainer_code`, `inference_code`, `podman_storage`, `xdg_runtime`, `worker_control`, `worker_gpus` (two), and `training_gpu`. Record the original worker container names' shared `initial_prefix` and their exact `initial_ids` in slot order. Use a distinct run-specific `worker_prefix` for their successors. |

```sh
python pilot_sequence.py --config "$COORDINATOR_CONFIG" --plan
python -u pilot_sequence.py --config "$COORDINATOR_CONFIG"
```

The plan check runs locally. The driver waits for the original baseline summary before releasing its inference workers, then evaluates T1 and T2 on the same two GPU slots. All three pre-evaluations must pass the frozen gate. On failure the driver writes a report and stops. On success it collects four fixed two-task batches per arm, evaluates each final checkpoint, and writes `pilot-results.json`. Track the current operation in `runtime/sequence/current.json`. Rerun the same command after an interruption. The driver verifies completed summaries and checkpoint receipts and reattaches to an update already accepted for that arm and batch. Cleanup releases the verified run-owned inference workers and stops any in-flight optimizer job owned by the controller. The private SSH connection stays available for inspection until the operator closes it. Checkpoints, native scores, and private run logs stay in their run directories.

The released demonstrations and environments come from the Allen Institute for AI. [SFT demonstrations](https://huggingface.co/datasets/allenai/tmax-sft) · [SFT environments and native grading records](https://huggingface.co/datasets/allenai/TMax-SFT-16.5K) · [RL environments](https://huggingface.co/datasets/allenai/TMax-15K) · [Source model](https://huggingface.co/Qwen/Qwen3-4B)

If the laptop sleeps or its managed SSH route disconnects, the coordinator records its next probe in `runtime/sequence/transport.json`. Probe intervals increase from one minute to five minutes and stop at the original deadline. The coordinator releases its inference workers when its authenticated connection still works. While disconnected, their host-side lease expires within three hours or at the experiment deadline, whichever comes first. On recovery it checks the pinned base identity and both inference workers, verifies hashes of preserved native scores and transcripts, and resumes unscored attempts. An `authentication_required` status means the operator must restore the same managed login and run `python pilot_remote.py --config "$TRANSPORT_CONFIG" route` once. While that status is active, the coordinator only checks for an already-authenticated connection. The final release receipt is `runtime/sequence/cleanup.json`.
