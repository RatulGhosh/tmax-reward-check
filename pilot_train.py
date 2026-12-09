"""Offline supervised and group-relative learning primitives for the pilot."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


PROJECTIONS = frozenset(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "chat_template.jinja")


def _digest_files(root, names):
    out = hashlib.sha256()
    for name in sorted(names):
        path = root / name
        out.update(name.encode() + b"\0")
        out.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as file:
            for block in iter(lambda: file.read(8 << 20), b""):
                out.update(block)
    return out.hexdigest()


def tokenizer_identity(root):
    """Identify a fast tokenizer and its chat template without loading model weights."""
    root = Path(root)
    names = [name for name in TOKENIZER_FILES if (root / name).is_file()]
    if not {"tokenizer.json", "tokenizer_config.json"}.issubset(names):
        raise ValueError("Expected a complete local fast-tokenizer snapshot")
    return _digest_files(root, names)


def checkpoint_identity(root):
    """Hash the actual local model/config and tokenizer bytes; ignore optimizer state."""
    root = Path(root)
    tokenizer_id = tokenizer_identity(root)
    index = root / "model.safetensors.index.json"
    weights = []
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
            raise ValueError("Invalid weight shard index")
        weights = [index.name, *shards]
    else:
        weights = ["model.safetensors"]
    weights.append("config.json")
    if (root / "generation_config.json").is_file():
        weights.append("generation_config.json")
    return {"policy_id": _digest_files(root, weights), "tokenizer_id": tokenizer_id}


def group_advantages(rewards):
    """Group-relative terminal return, using a population standard deviation."""
    if len(rewards) < 2 or any(type(r) not in (int, float) or r not in (0, 1) for r in rewards):
        raise ValueError("Expected at least two native binary scores")
    mean = sum(rewards) / len(rewards)
    scale = math.sqrt(mean * (1.0 - mean))
    return [(r - mean) / scale if scale else 0.0 for r in rewards]


def action_logprobs(hidden, head, ids, prompt_length, chunk_size=64):
    """Compute log p(a_t | state,a_<t); checkpoint chunks to bound vocabulary logits."""
    if hidden.ndim != 2 or ids.ndim != 1 or len(hidden) != len(ids) or not 0 < prompt_length < len(ids):
        raise ValueError("A turn needs a nonempty prompt and at least one sampled token")

    def logp(states, labels):
        return -F.cross_entropy(head(states).float(), labels, reduction="none")

    parts = []
    for start in range(prompt_length, len(ids), chunk_size):
        stop = min(start + chunk_size, len(ids))
        states, labels = hidden[start - 1:stop - 1], ids[start:stop]
        parts.append(checkpoint(logp, states, labels, use_reentrant=False) if torch.is_grad_enabled()
                     else logp(states, labels))
    return torch.cat(parts)


class LoRA(nn.Module):
    """BF16-compatible low-rank increment with alpha/rank = 1 and no dropout."""

    def __init__(self, projection, rank):
        super().__init__()
        self.base = projection.requires_grad_(False)
        kwargs = {"bias": False, "device": projection.weight.device, "dtype": projection.weight.dtype}
        self.a = nn.Linear(projection.in_features, rank, **kwargs)
        self.b = nn.Linear(rank, projection.out_features, **kwargs)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))

    @torch.no_grad()
    def merge(self):
        updated = self.base.weight.float() + self.b.weight.float() @ self.a.weight.float()
        self.base.weight.copy_(updated)
        return self.base


def validate_turn(turn, vocab_size, max_context):
    for key in ("prompt_ids", "response_ids"):
        ids = turn[key]
        if not isinstance(ids, list) or not ids or any(type(x) is not int or not 0 <= x < vocab_size for x in ids):
            raise ValueError(f"Invalid {key}")
    if len(turn["prompt_ids"]) + len(turn["response_ids"]) > max_context:
        raise ValueError("Recorded turn exceeds context budget; refusing to truncate")


def prepare_groups(groups, identity, attempts_per_group, vocab_size, max_context, seen):
    if not groups:
        raise ValueError("Empty rollout batch")
    used, attempt_ids, rows = set(seen), set(), []
    summary = {"new_groups": [], "mixed_groups": 0, "all_correct": 0, "all_wrong": 0, "tokens": 0}
    for group in groups:
        if any(group.get(key) != val for key, val in identity.items()):
            raise ValueError("Stale policy or tokenizer identity on rollout tape")
        gid = group["group_id"]
        if not isinstance(gid, str) or not gid or gid in used:
            raise ValueError("Duplicate, empty, or consumed rollout group")
        used.add(gid)
        summary["new_groups"].append(gid)
        attempts = group["attempts"]
        if len(attempts) != attempts_per_group:
            raise ValueError("Partial rollout group; finish all attempts before optimizing")
        rewards = [attempt["reward"] for attempt in attempts]
        advantages = group_advantages(rewards)
        field = "mixed_groups" if any(advantages) else ("all_correct" if all(rewards) else "all_wrong")
        summary[field] += 1
        for attempt, advantage in zip(attempts, advantages):
            aid = attempt["attempt_id"]
            if not isinstance(aid, str) or not aid or aid in attempt_ids:
                raise ValueError("Invalid or duplicate attempt identity")
            attempt_ids.add(aid)
            turns = attempt["turns"]
            if not isinstance(turns, list) or not turns and attempt["reward"] == 1:
                raise ValueError("A successful episode must contain a sampled action")
            for turn in turns:
                validate_turn(turn, vocab_size, max_context)
                summary["tokens"] += len(turn["response_ids"])
                rows.append((turn, advantage))
    return rows, summary


class MasterAdam:
    """AdamW with zero decay, FP32 master weights/moments, one tensor update at a time."""

    def __init__(self, parameters, lr, betas=(0.9, 0.95)):
        self.parameters = parameters
        self.lr, self.betas, self.step_number = lr, betas, 0
        self.state = {}

    @torch.no_grad()
    def step(self):
        params = list(self.parameters.values())
        if any(p.grad is None for p in params):
            raise ValueError("A trainable parameter received no gradient")
        norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params
        ]))
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient norm")
        self.step_number += 1
        scale = min(1.0, 1.0 / (float(norm) + 1e-6))
        b1, b2 = self.betas
        for name, p in self.parameters.items():
            grad = p.grad.detach().to(dtype=torch.float32, copy=True).mul_(scale)
            p.grad = None
            if name not in self.state:
                master = p.detach().to(dtype=torch.float32, copy=True)
                self.state[name] = (master, torch.zeros_like(master), torch.zeros_like(master))
            master, first, second = self.state[name]
            first.lerp_(grad, 1 - b1)
            second.mul_(b2).addcmul_(grad, grad, value=1 - b2)
            denom = second.sqrt().div_(math.sqrt(1 - b2**self.step_number)).add_(1e-8)
            master.addcdiv_(first, denom, value=-self.lr / (1 - b1**self.step_number))
            p.copy_(master)
        return float(norm)

    def save(self, root):
        from safetensors.torch import save_file

        root.mkdir(parents=True, exist_ok=True)
        if not self.step_number:
            raise ValueError("No optimizer step to save")
        for name, (master, first, second) in self.state.items():
            save_file({"master": master.cpu(), "first": first.cpu(), "second": second.cpu()},
                      str(root / (name + ".safetensors")))
        (root / "optimizer.json").write_text(json.dumps({"step": self.step_number, "lr": self.lr,
            "betas": self.betas, "names": list(self.parameters)}))

    @torch.no_grad()
    def restore(self, root, step_number):
        from safetensors.torch import load_file

        meta = json.loads((root / "optimizer.json").read_text())
        if (meta["names"] != list(self.parameters) or meta["lr"] != self.lr or
                meta["betas"] != list(self.betas) or meta["step"] != step_number):
            raise ValueError("Optimizer configuration, step or parameter names changed")
        for name, p in self.parameters.items():
            tensors = load_file(str(root / (name + ".safetensors")), device=str(p.device))
            values = tuple(tensors[k] for k in ("master", "first", "second"))
            if any(x.shape != p.shape or x.dtype != torch.float32 for x in values):
                raise ValueError(f"Invalid optimizer state for {name}")
            if not torch.equal(values[0].to(p.dtype), p):
                raise ValueError(f"Master/rollout weight mismatch for {name}")
            self.state[name] = values
        self.step_number = step_number


def _prepare_model(root, device, method):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        use_safetensors=True,
    ).to(device)
    if model.config.model_type != "qwen3" or model.config.attention_dropout:
        raise ValueError("The pilot requires Qwen3 with zero attention dropout")
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapters = {}
    if method == "grpo":
        model.requires_grad_(True)
    else:
        model.requires_grad_(False)
        targets = [(n, mod) for n, mod in model.named_modules() if n.rsplit(".", 1)[-1] in PROJECTIONS]
        if len(targets) != len(PROJECTIONS) * model.config.num_hidden_layers:
            raise ValueError("Expected seven matched projections per transformer layer")
        for name, projection in targets:
            if not isinstance(projection, nn.Linear) or projection.bias is not None:
                raise ValueError(f"Unexpected projection type: {name}")
            if method == "dense":
                projection.weight.requires_grad_(True)
            else:
                adapter = LoRA(projection, 64)
                model.set_submodule(name, adapter)
                adapters[name] = adapter
    return model, adapters


def _hidden(model, turn):
    ids = torch.tensor(turn["prompt_ids"] + turn["response_ids"], dtype=torch.long, device=model.device)
    hidden = model.model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state[0]
    return hidden, ids


def _accumulate(model, turn, scale, total_tokens):
    hidden, ids = _hidden(model, turn)
    logp = action_logprobs(hidden, model.get_output_embeddings(), ids, len(turn["prompt_ids"]))
    if scale is None:
        loss = -logp.sum() / total_tokens
    else:
        # Exactly one on-policy epoch and one optimizer step per whole tape. All
        # microbatches use the identical frozen sampling checkpoint until step().
        ratio = torch.exp(logp - logp.detach())
        surrogate = torch.minimum(ratio * scale, ratio.clamp(0.8, 1.2) * scale)
        loss = -surrogate.sum() / total_tokens
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("Nonfinite turn loss")
    loss.backward()


def step_receipt(method, step, tokens, device, started):
    receipt = {"event": "optimizer_step", "method": method, "optimizer_step": step,
               "assistant_tokens": tokens, "elapsed_seconds": round(time.monotonic() - started, 3),
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0}
    print(json.dumps(receipt), flush=True)


def _sft_pass(args, examples, identity, model, optimizer):
    episodes, seen = [], set()
    for row in examples:
        tid = row["trajectory_id"]
        if not tid or tid in seen or row["tokenizer_id"] != identity["tokenizer_id"] or not row["turns"]:
            raise ValueError("Repeated, empty, or differently tokenized teacher episode")
        seen.add(tid)
        for turn in row["turns"]:
            validate_turn(turn, model.config.vocab_size, args.max_context)
        episodes.append(row["turns"])
    unique_tokens = sum(len(turn["response_ids"]) for turns in episodes for turn in turns)
    if not episodes:
        raise ValueError("Empty teacher dataset")
    target = args.target_tokens or unique_tokens
    rng = random.Random(args.seed)
    count, batch_tokens, batches, batch = 0, 0, 0, []
    while count < target:
        rng.shuffle(episodes)
        for turns in episodes:
            for turn in turns:
                length = len(turn["response_ids"])
                count += length
                batch_tokens += length
                batch.append(turn)
                if batch_tokens >= args.batch_target_tokens or count >= target:
                    for item in batch:
                        _accumulate(model, item, None, batch_tokens)
                    optimizer.step()
                    batches += 1
                    step_receipt(args.method, batches, count, args.device, args.started)
                    batch_tokens, batch = 0, []
                if count >= target:
                    break
            if count >= target:
                break
    return {"target_tokens": count, "requested_target_tokens": target,
            "unique_target_tokens": unique_tokens, "optimizer_steps": batches}, episodes[0][0]


@torch.no_grad()
def _probe(model, turn):
    ids = torch.tensor(turn["prompt_ids"][:64], device=model.device).unsqueeze(0)
    out = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
    return model.get_output_embeddings()(out).float()


def _copy_snapshot(src, dest):
    for path in src.iterdir():
        if path.is_file() and (path.name in TOKENIZER_FILES or path.name in
                {"config.json", "generation_config.json", "model.safetensors.index.json"} or
                path.name.startswith("model") and path.suffix == ".safetensors"):
            shutil.copyfile(path, dest / path.name)


def _run(args, dest):
    from transformers import AutoConfig

    identity = checkpoint_identity(args.model)
    state_path = args.model / "pilot_state.json"
    prior = json.loads(state_path.read_text()) if state_path.exists() else {}
    if prior and prior.get("checkpoint") != identity:
        raise ValueError("Recorded checkpoint identity does not match snapshot bytes")
    path = args.examples if args.command == "sft" else args.groups
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as tape:
        for line in tape:
            digest.update(line)
            rows.append(json.loads(line))
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if args.max_context > cfg.max_position_embeddings:
        args.max_context = cfg.max_position_embeddings
    inherited = prior if prior.get("stage") == "grpo" else {}
    if args.command == "sft" and inherited:
        raise ValueError("SFT must start from the original student checkpoint")
    state = {"stage": args.command, "parent": identity, "input_sha256": digest.hexdigest(),
             "seed": args.seed, "lr": args.lr}
    if args.command == "grpo":
        seen = inherited.get("consumed_groups", [])
        weighted, summary = prepare_groups(rows, identity, args.attempts_per_group, cfg.vocab_size,
                                           args.max_context, seen)
        state.update(summary)
        state["consumed_groups"] = [*seen, *summary["new_groups"]]
        state["optimizer_steps"] = inherited.get("optimizer_steps", 0)
        state["total_rl_assistant_tokens"] = inherited.get("total_rl_assistant_tokens", 0) + summary["tokens"]
        if inherited and args.lr != inherited["lr"]:
            raise ValueError("The GRPO learning rate cannot change between updates")
        if not any(a != 0 for _, a in weighted):
            _copy_snapshot(args.model, dest)
            if state["optimizer_steps"]:
                shutil.copytree(args.model / "pilot_optimizer", dest / "pilot_optimizer")
            state["updated"] = False
            return state
    model, adapters = _prepare_model(args.model, args.device, args.method if args.command == "sft" else "grpo")
    optimizer = MasterAdam({n: p for n, p in model.named_parameters() if p.requires_grad}, lr=args.lr)
    if args.command == "sft":
        stats, probe = _sft_pass(args, rows, identity, model, optimizer)
        state.update(stats)
        state["method"] = args.method
        state["trainable_parameters"] = sum(p.numel() for p in optimizer.parameters.values())
        del optimizer
        if adapters:
            model.eval()
            before = _probe(model, probe)
            for name, adapter in adapters.items():
                model.set_submodule(name, adapter.merge())
            delta = _probe(model, probe) - before
            rms = float(delta.square().mean().sqrt())
            state["merge_rms_logits"] = rms
            if not math.isfinite(rms) or rms > args.merge_max_rms:
                raise ValueError(f"LoRA merge RMS logit error {rms} exceeds {args.merge_max_rms}")
    else:
        if state["optimizer_steps"]:
            optimizer.restore(args.model / "pilot_optimizer", state["optimizer_steps"])
        for turn, advantage in weighted:
            if advantage:
                _accumulate(model, turn, advantage, summary["tokens"])
        state["gradient_norm"] = optimizer.step()
        state["optimizer_steps"] = optimizer.step_number
        state["updated"] = True
        step_receipt("grpo", optimizer.step_number, state["total_rl_assistant_tokens"], args.device, args.started)
        optimizer.save(dest / "pilot_optimizer")
    model.save_pretrained(dest, safe_serialization=True, max_shard_size="4GB")
    for name in TOKENIZER_FILES:
        if (args.model / name).is_file():
            shutil.copyfile(args.model / name, dest / name)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    identity = commands.add_parser("identity")
    identity.add_argument("--model", type=Path, required=True)
    sft = commands.add_parser("sft")
    grpo = commands.add_parser("grpo")
    for p in (sft, grpo):
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--lr", type=float)
        p.add_argument("--max-context", type=int, default=16384)
    sft.add_argument("--examples", type=Path, required=True)
    sft.add_argument("--method", choices=("dense", "lora"), required=True)
    sft.add_argument("--target-tokens", type=int, help="Repeat seeded passes until this many targets; default one pass")
    sft.add_argument("--batch-target-tokens", type=int, default=16384)
    sft.add_argument("--merge-max-rms", type=float, default=0.1)
    grpo.add_argument("--groups", type=Path, required=True)
    grpo.add_argument("--attempts-per-group", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "identity":
        print(json.dumps(checkpoint_identity(args.model)))
        return
    if args.lr is None:
        args.lr = (3e-5 if args.method == "lora" else 3e-6) if args.command == "sft" else 1e-6
    if not math.isfinite(args.lr) or args.lr <= 0 or args.max_context < 2:
        parser.error("The learning rate and context budget must be positive")
    if args.command == "sft" and (args.target_tokens is not None and args.target_tokens < 1 or
            args.batch_target_tokens < 1 or not math.isfinite(args.merge_max_rms) or args.merge_max_rms < 0):
        parser.error("Invalid SFT batch, exposure, or merge tolerance")
    if args.command == "grpo" and args.attempts_per_group < 2:
        parser.error("GRPO requires at least two attempts per group")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        parser.error("This memory-bounded pilot trainer uses a single device per learner")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("A CUDA device with BF16 support is required")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Provide a new output directory in an existing parent")
    torch.manual_seed(args.seed)
    args.started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".pilot-checkpoint-", dir=args.output.parent) as tmp:
        dest = Path(tmp)
        state = _run(args, dest)
        state["checkpoint"] = checkpoint_identity(dest)
        state["elapsed_seconds"] = round(time.monotonic() - args.started, 3)
        state["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
        (dest / "pilot_state.json").write_text(json.dumps(state, indent=2) + "\n")
        dest.rename(args.output)
    print(json.dumps(state))


if __name__ == "__main__":
    main()
