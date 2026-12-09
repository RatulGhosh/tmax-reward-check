"""Serve a frozen, local Qwen3 checkpoint on a private Unix socket."""

import json
import os
import queue
import signal
import socketserver
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList


SOCKET = "/ipc/model.sock"
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_CONTEXT = 16384
MAX_BATCH = 8
BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command in the task environment. Files persist across calls.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command to execute."}},
            "required": ["command"],
        },
    },
}


@dataclass
class Job:
    prompt: list[int]
    limit: int
    seed: int
    answer: queue.Queue


def read_job(raw, tokenizer):
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("request exceeds byte limit")
    req = json.loads(raw)
    limit = req.get("max_new_tokens", 2048)
    seed = req["seed"]
    if type(limit) is not int or not 1 <= limit <= 2048:
        raise ValueError("invalid max_new_tokens")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("invalid seed")
    messages = req["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    prompt = tokenizer.apply_chat_template(
        messages, tools=[BASH], tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    if len(prompt) >= MAX_CONTEXT:
        raise ValueError(f"context exhausted at {len(prompt)} tokens")
    return Job(prompt, min(limit, MAX_CONTEXT - len(prompt)), seed, queue.Queue(maxsize=1))


class SampleEachSequence:
    """Draw from each row's unmodified distribution with its own RNG stream."""

    def __init__(self, jobs, prompt_width, eos):
        self.generators = [torch.Generator(device="cuda").manual_seed(job.seed) for job in jobs]
        self.limits = [job.limit for job in jobs]
        self.prompt_width = prompt_width
        self.eos = eos

    def __call__(self, input_ids, scores):
        step = input_ids.size(1) - self.prompt_width
        noise = torch.empty_like(scores, dtype=torch.float32)
        for row, generator in enumerate(self.generators):
            noise[row].exponential_(generator=generator)
        chosen = (scores.float() - noise.log_()).argmax(dim=-1, keepdim=True)
        for row, limit in enumerate(self.limits):
            if step >= limit:
                chosen[row, 0] = self.eos
        return scores.fill_(float("-inf")).scatter_(1, chosen, 0.0)


@torch.inference_mode()
def generate(jobs, model, tokenizer, training_identity=None):
    padded = tokenizer.pad(
        {"input_ids": [j.prompt for j in jobs]}, padding=True, return_tensors="pt"
    ).to("cuda")
    width = padded["input_ids"].shape[1]
    eos_ids = model.generation_config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    sampler = SampleEachSequence(jobs, width, tokenizer.eos_token_id)
    sequences = model.generate(
        **padded,
        max_new_tokens=max(j.limit for j in jobs),
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,
        top_k=None,
        top_p=None,
        temperature=None,
        repetition_penalty=1.0,
        logits_processor=LogitsProcessorList([sampler]),
    )
    for job, full in zip(jobs, sequences[:, width:].tolist()):
        generated = full[:job.limit]
        eos = next((i for i, token in enumerate(generated) if token in eos_ids), None)
        content = generated if eos is None else generated[:eos]
        answer = {
            "text": tokenizer.decode(content, skip_special_tokens=False),
            "prompt_tokens": len(job.prompt),
            "generated_tokens": len(generated) if eos is None else eos + 1,
            "finish_reason": "length" if eos is None else "stop",
        }
        if training_identity is not None:
            answer.update(training_identity)
            answer["prompt_ids"] = job.prompt
            answer["response_ids"] = generated[:answer["generated_tokens"]]
        job.answer.put(answer)


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    expected_uuid = os.environ["EXPECTED_GPU_UUID"].lower().removeprefix("gpu-")
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    if torch.cuda.device_count() != 1 or actual_uuid != expected_uuid:
        raise RuntimeError(f"CUDA device selection mismatch: expected {expected_uuid}, saw {actual_uuid}")
    training_identity = None
    if os.environ.get("TMAX_PILOT_TOKENS") == "1":
        from pilot_train import checkpoint_identity
        training_identity = checkpoint_identity(Path("/model"))
    tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        "/model", local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa"
    ).eval()
    jobs = queue.Queue(maxsize=64)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(600)
            try:
                job = read_job(self.rfile.readline(MAX_REQUEST_BYTES + 1), tokenizer)
                jobs.put(job, timeout=30)
                response = job.answer.get(timeout=600)
            except Exception as error:
                response = {"error": f"{type(error).__name__}: {error}"}
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode() + b"\n")

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
        request_queue_size = 64

    # This private socket directory is dedicated to this worker.
    path = Path(SOCKET)
    if path.is_socket():
        path.unlink()
    server = Server(SOCKET, Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: exit(0))
    print(f"Ready on {SOCKET} ({model.config._name_or_path}, {torch.cuda.get_device_name()}, {actual_uuid})", flush=True)
    try:
        while True:
            batch = [jobs.get()]
            deadline = time.monotonic() + 0.075
            while len(batch) < MAX_BATCH:
                try:
                    batch.append(jobs.get(timeout=max(0, deadline - time.monotonic())))
                except queue.Empty:
                    break
            try:
                generate(batch, model, tokenizer, training_identity)
            except Exception as error:
                traceback.print_exc()
                for job in batch:
                    if job.answer.empty():
                        job.answer.put({"error": f"{type(error).__name__}: {error}"})
                if isinstance(error, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
    finally:
        server.shutdown()
        server.server_close()
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
