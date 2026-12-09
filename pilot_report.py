"""Compare the three matched development evaluations and evaluate the pilot gate."""

import argparse
import json
from pathlib import Path
import statistics

from pilot_collect import DEV_SHA256


def load_summary(path):
    v = json.loads(path.read_text())
    scores = v["successes_per_task"]
    if (v["mode"] != "development" or v["tasks_sha256"] != DEV_SHA256 or
            len(scores) != 40 or v["n_groups"] != 40 or v["attempts"] != 160 or
            any(type(n) is not int or not 0 <= n <= 4 for n in scores.values()) or
            sum(scores.values()) != v["successes"] or
            sum(0 < n < 4 for n in scores.values()) != v["mixed_groups"] or
            v["generated_tokens"] <= 0):
        raise ValueError(f"Inconsistent evaluation: {path}")
    # Two four-attempt groups make one optimizer batch in this pilot.
    projected = 4_000_000 / (v["generated_tokens"] / 20)
    return v, {"successes": v["successes"], "attempts": 160, "mean_reward": v["successes"] / 160,
               "mixed_groups": v["mixed_groups"], "groups": 40, "generated_tokens": v["generated_tokens"],
               "projected_two_group_batches_at_4M": projected,
               "passes_initial_gate": v["mixed_groups"] >= 4 and projected >= 20}


def compare(summaries):
    ref = summaries[0][0]
    for item, _ in summaries[1:]:
        if (set(item["successes_per_task"]) != set(ref["successes_per_task"]) or
                any(item[k] != ref[k] for k in ("paired_seed", "image", "tokenizer_id"))):
            raise ValueError("Evaluations have different tasks, seeds, CPU image, or tokenizer")
    dense = summaries[1][0]["successes_per_task"]
    lora = summaries[2][0]["successes_per_task"]
    deltas = [(lora[k] - dense[k]) / 4 for k in dense]
    return {"arms": dict(zip(("T0", "T1", "T2"), (r for _, r in summaries))),
            "T2_minus_T1_paired_mean_reward": statistics.mean(deltas),
            "tasks_favoring_T2": sum(d > 0 for d in deltas),
            "tasks_favoring_T1": sum(d < 0 for d in deltas)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pre", type=Path, nargs=3, metavar=("T0", "T1", "T2"), required=True)
    p.add_argument("--post", type=Path, nargs=3, metavar=("T0", "T1", "T2"))
    args = p.parse_args()
    pre = [load_summary(path) for path in args.pre]
    out = {"pre": compare(pre), "all_initializations_pass": all(v["passes_initial_gate"] for _, v in pre)}
    if args.post:
        if not out["all_initializations_pass"]:
            p.error("The predeclared rule stops the comparison before RL if a gate fails")
        post = [load_summary(path) for path in args.post]
        for before, after in zip(pre, post):
            for key in ("paired_seed", "image", "tokenizer_id", "tasks_sha256"):
                if before[0][key] != after[0][key]:
                    p.error("Pre- and post-RL evaluations are incompatible")
        out["post"] = compare(post)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
