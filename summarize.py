"""Validate episode identities and binary native rewards and apply the frozen gate."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def summarize(tasks_path, manifest_path, results_dir):
    data = tasks_path.read_bytes()
    manifest = json.loads(manifest_path.read_text())
    task_ids = [json.loads(line)["task_id"] for line in data.splitlines()]
    if hashlib.sha256(data).hexdigest() != manifest["tasks_sha256"]:
        raise ValueError("Task bytes differ from the frozen manifest")
    if task_ids != manifest["task_ids"] or len(set(task_ids)) != 40:
        raise ValueError("Expected the original 40 distinct tasks in order")
    scores = {task: {} for task in task_ids}
    for path in sorted(results_dir.glob("*.json")):
        run = json.loads(path.read_text())
        task, index = run["task_id"], run["attempt"]
        if task not in scores or type(index) is not int or index not in range(1, 5) or index in scores[task]:
            raise ValueError(f"Unexpected or duplicated attempt in {path}")
        if run["status"] != "scored" or type(run["reward"]) is not int or run["reward"] not in (0, 1):
            raise ValueError(f"Invalid reward in {path}")
        if run["job"] != task_ids.index(task) * 4 + index:
            raise ValueError(f"Attempt identity mismatch in {path}")
        scores[task][index] = run["reward"]
    histogram = [0] * 5
    table = []
    for task, attempts in scores.items():
        row = [attempts.get(i) for i in range(1, 5)]
        total = sum(attempts.values())
        if len(attempts) == 4:
            histogram[total] += 1
        table.append([task, *row, total if len(attempts) == 4 else None])
    mixed = sum(histogram[1:4])
    completed = sum(len(s) for s in scores.values())
    return {
        "tasks_sha256": manifest["tasks_sha256"],
        "scored_attempts": completed,
        "successful_attempts": sum(sum(s.values()) for s in scores.values()),
        "complete_tasks": sum(histogram),
        "task_counts_by_number_of_successes_0_through_4": histogram,
        "mixed_tasks": mixed,
        "required_mixed_tasks": 4,
        "decision": ("start_three_arm_pilot" if mixed >= 4 else "insufficient_mixed_rewards")
                    if completed == 160 else "incomplete",
    }, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary, table = summarize(args.tasks, args.manifest, args.results)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        (args.output / "reward-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (args.output / "per-task-rewards.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["task_id", "attempt_1", "attempt_2", "attempt_3", "attempt_4", "successes"])
            writer.writerows(table)


if __name__ == "__main__":
    main()
