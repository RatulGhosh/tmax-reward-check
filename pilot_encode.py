"""Prepare assistant-only Qwen3 SFT targets from verified teacher transcripts."""

import argparse
import hashlib
import json
from pathlib import Path

from run_check import SYSTEM


def encode_episode(row, tokenizer, bash_tool, max_context):
    history = [{"role": "system", "content": SYSTEM}]
    turns = []
    omitted = 0
    for message in row["messages"]:
        role = message["role"]
        if role == "system":
            continue
        if role not in {"user", "assistant", "tool"}:
            raise ValueError(f"Unexpected role {role!r}")
        if role == "assistant":
            # The inference prompt already includes Qwen's empty thinking block.
            # Only score the assistant action and its EOS. Never score the history.
            prompt = tokenizer.apply_chat_template(
                history, tools=[bash_tool], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            )
            closed = tokenizer.apply_chat_template(
                history + [message], tools=[bash_tool], tokenize=False,
                add_generation_prompt=False, enable_thinking=False,
            )
            prefix = tokenizer.decode(prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if not closed.startswith(prefix) or not closed.endswith("<|im_end|>\n"):
                raise ValueError("Closed teacher turn does not extend the exact inference prefix")
            body = closed[len(prefix):].removesuffix("<|im_end|>\n")
            if "<|im_" in body or "<think>" in body or "</think>" in body:
                raise ValueError("Unexpected control tokens in teacher target")
            target = tokenizer.encode(body, add_special_tokens=False) + [tokenizer.eos_token_id]
            if len(prompt) + len(target) > max_context:
                omitted += 1
            else:
                turns.append({"prompt_ids": prompt, "response_ids": target})
        history.append(message)
    if not turns:
        raise ValueError(f"No supervised actions fit for {row['trajectory_id']}")
    return turns, omitted


def main():
    from qwen_worker import BASH
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-context", type=int, default=16384)
    args = parser.parse_args()
    raw = args.examples.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError("Teacher selection hash mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 256 or len({row["trajectory_id"] for row in rows}) != 256:
        raise ValueError("Expected 256 distinct verified teacher trajectories")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    from pilot_train import tokenizer_identity
    tokenizer_id = tokenizer_identity(args.model)
    encoded = []
    omitted_total = targets = 0
    for row in rows:
        turns, omitted = encode_episode(row, tokenizer, BASH, args.max_context)
        encoded.append({"trajectory_id": row["trajectory_id"], "task_id": row["task_id"],
                        "tokenizer_id": tokenizer_id, "turns": turns})
        omitted_total += omitted
        targets += sum(len(turn["response_ids"]) for turn in turns)
    with args.output.open("x") as out:
        for row in encoded:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps({"trajectories": len(rows), "target_tokens": targets,
                      "overlength_actions_omitted": omitted_total,
                      "encoded_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
