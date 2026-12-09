"""Coordinate four independent terminal episodes per frozen TMax development task."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import time
import traceback

import terminal_env


SYSTEM = (
    "You are using a Linux terminal to complete the user's task. Inspect the supplied "
    "files and make the requested changes using the bash tool. Send one tool call "
    "at a time. The filesystem persists across tool calls. When you have completed "
    "the task, return a final answer without a tool call."
)
ATTEMPTS = 4
TURN_LIMIT = 64
RESPONSE_LIMIT = 16384
ACTION_LIMIT = 2048
EPISODE_SECONDS = 900
MODEL_REPLY_TIMEOUT = 720
GRADING_GRACE = 180


class InferenceFailure(RuntimeError):
    pass


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def append_event(path, value):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False) + "\n")


def turn_seed(task_id, attempt, turn, seed_namespace="tmax-mixed-dec08-v1"):
    value = f"{seed_namespace}/{task_id}/{attempt}/{turn}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") >> 1


def model_call(socket_path, messages, seed, limit):
    request = json.dumps(dict(messages=messages, seed=seed, max_new_tokens=limit))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(MODEL_REPLY_TIMEOUT)
        connection.connect(str(socket_path))
        connection.sendall(request.encode() + b"\n")
        with connection.makefile("rb") as stream:
            response = stream.readline(2**22)
    if not response:
        raise InferenceFailure("Inference socket closed without a reply")
    result = json.loads(response)
    if "error" in result:
        detail = str(result["error"])
        if any(term in detail.lower() for term in ("context limit", "context length", "context window", "context exhausted", "prompt too long", "prompt exceeds")):
            return {"finish_reason": "context", "generated_tokens": 0, "text": ""}
        raise InferenceFailure(detail)
    return result


def parse_action(text):
    calls = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.S)
    if not calls and "<tool_call" not in text and "</tool_call>" not in text:
        return None
    if len(calls) != 1:
        raise ValueError("Send exactly one complete bash tool call.")
    try:
        call = json.loads(calls[0])
        args = call["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if call["name"] != "bash" or not isinstance(args["command"], str) or not args["command"].strip():
            raise ValueError
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("The bash tool requires one string argument named command.") from exc
    return args["command"]


def run_episode(job, task, worker, root, image, invocation, seed_namespace="tmax-mixed-dec08-v1"):
    global_id = job + 1
    attempt = job % ATTEMPTS + 1
    task_id = task["task_id"]
    episode_key = f"{global_id:03d}-{task_id}-{attempt}"
    final_path = root / "results" / (episode_key + ".json")
    if final_path.is_file():
        existing = json.loads(final_path.read_text())
        if existing["task_id"] != task_id or existing["attempt"] != attempt:
            raise RuntimeError("Prior episode has a conflicting identity")
        return existing
    event_path = root / "events" / f"{episode_key}-{invocation}.jsonl"
    started = time.time()
    worker_name = worker.parent.name if worker.name == "model.sock" else worker.name
    result = dict(task_id=task_id, attempt=attempt, job=global_id, gpu_worker=worker_name,
                  started=started, turns=0, generated_tokens=0, actions=0)
    env = None
    try:
        # The workspace must outlive the action deadline so the native verifier
        # can collect the last state, including when a generation times out.
        env = terminal_env.create(task, image=image, run_id=f"tmaxrc-{global_id:03d}-{invocation}",
                                  timeout_s=EPISODE_SECONDS + MODEL_REPLY_TIMEOUT + GRADING_GRACE)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["description"]}]
        remaining_errors = 3
        episode_start = time.monotonic()
        stop_reason = "turn_limit"
        for turn in range(1, TURN_LIMIT + 1):
            if time.monotonic() - episode_start >= EPISODE_SECONDS:
                stop_reason = "time_limit"
                break
            budget = RESPONSE_LIMIT - result["generated_tokens"]
            if budget <= 0:
                stop_reason = "response_limit"
                break
            seed = turn_seed(task_id, attempt, turn, seed_namespace)
            response = model_call(worker, messages, seed, min(ACTION_LIMIT, budget))
            result["turns"] = turn
            result["generated_tokens"] += response["generated_tokens"]
            expired = time.monotonic() - episode_start >= EPISODE_SECONDS
            append_event(event_path, {"turn": turn, "seed": seed, "model": response,
                                      "within_action_deadline": not expired})
            if expired:
                stop_reason = "time_limit"
                break
            if response["finish_reason"] == "context":
                stop_reason = "context_limit"
                break
            text = response["text"]
            try:
                command = parse_action(text)
            except ValueError as exc:
                remaining_errors -= 1
                if not remaining_errors:
                    stop_reason = "format_limit"
                    break
                messages.extend([{"role": "assistant", "content": text}, {"role": "user", "content": str(exc)}])
                continue
            if command is None:
                stop_reason = "completion" if response["finish_reason"] == "stop" else "incomplete_action"
                break
            messages.append({"role": "assistant", "content": text.split("<tool_call>")[0].strip(),
                             "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": command}}}]})
            output, code = env.execute(command)
            result["actions"] += 1
            # Keep the beginning and the end of large terminal outputs. This is
            # a transcript limit only; the verifier uses the complete filesystem.
            if len(output) > 8000:
                output = output[:4000] + "\n[output shortened]\n" + output[-4000:]
            observation = f"Exit code: {code}\n{output}"
            messages.append({"role": "tool", "content": observation})
            append_event(event_path, {"turn": turn, "action_exit_code": code, "observation": observation})
        reward = env.grade()
        if type(reward) not in (bool, int) or reward not in (0, 1):
            raise RuntimeError(f"Non-binary native reward: {reward!r}")
        result.update(status="scored", reward=int(reward), stop_reason=stop_reason,
                      event_file=event_path.name)
    except Exception:
        result.update(status="infrastructure_error", error=traceback.format_exc(limit=8))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                result["cleanup_error"] = traceback.format_exc(limit=3)
        result["elapsed_s"] = round(time.time() - started, 3)
    if result["status"] == "scored":
        write_json(final_path, result)
    else:
        write_json(root / "errors" / f"{episode_key}-{invocation}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--workers", nargs="+", required=True, type=Path)
    parser.add_argument("--parallel-per-worker", type=int, default=6)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=160)
    args = parser.parse_args()
    data = args.tasks.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError("Frozen task hash mismatch")
    tasks = [json.loads(line) for line in data.splitlines()]
    if len(tasks) != 40 or len({t["task_id"] for t in tasks}) != 40:
        raise ValueError("Expected 40 distinct frozen tasks")
    invocation = str(time.time_ns())[-12:]
    for stem in ("results", "errors", "events"):
        (args.root / stem).mkdir(exist_ok=True, mode=0o700)
    with concurrent.futures.ThreadPoolExecutor(len(args.workers) * args.parallel_per_worker) as executor:
        jobs = {}
        for job in range(args.first - 1, args.last):
            worker = args.workers[job % len(args.workers)]
            future = executor.submit(run_episode, job, tasks[job // ATTEMPTS], worker, args.root, args.image, invocation)
            jobs[future] = job
        for future in concurrent.futures.as_completed(jobs):
            result = future.result()
            print(json.dumps({k: result[k] for k in ("job", "task_id", "attempt", "status", "reward", "stop_reason",
                              "generated_tokens", "elapsed_s") if k in result}), flush=True)


if __name__ == "__main__":
    main()
