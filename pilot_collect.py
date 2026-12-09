"""Collect a matched development evaluation or one on-policy TMax optimizer batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import uuid

from run_check import ATTEMPTS, run_episode, write_json
from terminal_env import preflight


DEV_SHA256 = "05ce76ffb0128202c40c67fede7d2372049e2e65c0339ab4ce96dd93aa486ad0"


def inference_disconnect(record):
    if record.get("status") != "infrastructure_error":
        return False
    trace = record.get("error", "").splitlines()
    frames = [line for line in trace if line.startswith('  File "')]
    if not frames or not frames[-1].endswith(", in model_call"):
        return False
    return bool(re.fullmatch(
        r"(?:Connection(?:Refused|Reset|Aborted)Error|BrokenPipeError|FileNotFoundError): \[Errno \d+\] .+|"
        r"(?:run_check\.)?InferenceFailure: Inference socket closed without a reply", trace[-1]))


def grouped(tasks, records, root, policy_id, tokenizer_id):
    groups = []
    for offset, task in enumerate(tasks):
        tid = task["task_id"]
        group = {"group_id": tid, "policy_id": policy_id, "tokenizer_id": tokenizer_id,
                 "attempts": []}
        for a in range(ATTEMPTS):
            record = records[offset * ATTEMPTS + a]
            if (record["task_id"], record["attempt"], record["status"]) != (tid, a + 1, "scored"):
                raise ValueError(f"Missing native reward for {tid}, attempt {a+1}")
            path = root / "events" / record["event_file"]
            turns = []
            for text in path.read_text().splitlines():
                event = json.loads(text)
                model = event.get("model")
                if model is None or model["finish_reason"] == "context":
                    continue
                if (model.get("policy_id"), model.get("tokenizer_id")) != (policy_id, tokenizer_id):
                    raise ValueError("Rollout worker returned a different policy or tokenizer")
                if len(model["response_ids"]) != model["generated_tokens"] or len(model["prompt_ids"]) != model["prompt_tokens"]:
                    raise ValueError("Rollout token accounting differs from sampled IDs")
                if event["within_action_deadline"]:
                    turns.append({k: model[k] for k in ("prompt_ids", "response_ids")})
            group["attempts"].append({"attempt_id": f"{tid}/{a+1}", "reward": record["reward"],
                                      "turns": turns})
        groups.append(group)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--tasks-sha256", required=True)
    p.add_argument("--mode", choices=("development", "train"), required=True)
    p.add_argument("--batch", type=int, default=0, help="Zero-based pair in the frozen RL inventory")
    p.add_argument("--policy-id", required=True)
    p.add_argument("--tokenizer-id", required=True)
    p.add_argument("--paired-seed", type=int, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--workers", nargs="+", required=True, type=Path)
    p.add_argument("--parallel-per-worker", type=int, default=4)
    args = p.parse_args()
    content = args.tasks.read_bytes()
    if hashlib.sha256(content).hexdigest() != args.tasks_sha256:
        p.error("Task inventory differs from the frozen manifest")
    tasks = [json.loads(line) for line in content.splitlines()]
    if not tasks or len(tasks) != len({t["task_id"] for t in tasks}):
        p.error("Expected a nonempty inventory of distinct task IDs")
    if args.mode == "development":
        if args.tasks_sha256 != DEV_SHA256 or len(tasks) != 40 or args.batch != 0:
            p.error("Development evaluation requires the original 40 tasks")
    else:
        if args.tasks_sha256 == DEV_SHA256 or not 0 <= args.batch < len(tasks) // 2:
            p.error("Training requires a fresh, full pair of tasks")
        from pilot_data import verify_rl_inventory
        verify_rl_inventory(tasks)
        tasks = tasks[2 * args.batch:2 * args.batch + 2]
    if not 1 <= args.parallel_per_worker <= 8 or not args.image.startswith("sha256:"):
        p.error("Use a content-addressed CPU image and 1–8 episodes per GPU worker")
    args.root.mkdir(parents=True, exist_ok=True)
    for part in ("results", "events", "errors"):
        (args.root / part).mkdir(mode=0o700, exist_ok=True)
    contract = {"policy_id": args.policy_id, "tokenizer_id": args.tokenizer_id,
                "mode": args.mode, "batch": args.batch, "tasks_sha256": args.tasks_sha256,
                "paired_seed": args.paired_seed, "image": args.image}
    contract_path = args.root / "collection.json"
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            p.error("This output directory belongs to a different collection")
    else:
        with contract_path.open("x") as f:
            json.dump(contract, f)
    for task in tasks:
        preflight(task, image=args.image)
    seed_space = f"tmax-pilot/{args.paired_seed}/{args.mode}/{args.batch}"
    start = time.monotonic()
    layout = [task for task in tasks for _ in range(ATTEMPTS)]
    records = [None] * len(layout)
    pending = list(range(len(layout)))
    other_failures = set()
    with ThreadPoolExecutor(len(args.workers) * args.parallel_per_worker) as pool:
        for _ in range(3):
            invocation = uuid.uuid4().hex[:12]
            jobs = {i: pool.submit(run_episode, i, layout[i], args.workers[i % len(args.workers)],
                                   args.root, args.image, invocation, seed_space) for i in pending}
            for i, job in jobs.items():
                records[i] = job.result()
            pending = [i for i in pending if records[i]["status"] != "scored"]
            other_failures.update(i for i in pending if not inference_disconnect(records[i]))
            if not pending:
                break
        if pending:
            if not other_failures.intersection(pending):
                print(f"Inference transport interrupted for {len(pending)} unscored slots", flush=True)
                raise SystemExit(75)
            raise RuntimeError(f"Missing native scores after retries for jobs: {[i+1 for i in pending]}")
    groups = grouped(tasks, records, args.root, args.policy_id, args.tokenizer_id)
    # Only a complete, identity-checked batch can become optimizer input.
    if args.mode == "train":
        tmp = args.root / "groups.jsonl.partial"
        with tmp.open("w") as f:
            for g in groups:
                f.write(json.dumps(g, separators=(",", ":")) + "\n")
        tmp.replace(args.root / "groups.jsonl")
    totals = [sum(a["reward"] for a in g["attempts"]) for g in groups]
    write_json(args.root / "summary.json", {
        **contract, "attempts": len(records), "successes": sum(totals),
        "mixed_groups": sum(0 < total < ATTEMPTS for total in totals),
        "n_groups": len(groups), "generated_tokens": sum(r["generated_tokens"] for r in records),
        "this_invocation_wall_seconds": time.monotonic() - start,
        "successes_per_task": dict(zip((t["task_id"] for t in tasks), totals)),
    })


if __name__ == "__main__":
    main()
