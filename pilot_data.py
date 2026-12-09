"""Build the bounded pilot datasets from pinned public AllenAI TMax releases.

Supply the local TMax-15K data/train-00000-of-00001.parquet and tasks.zip,
TMax-SFT-16.5K environments and success-only tmax-sft parquet. Cache aliases,
source revisions, and SHA-256s are recorded below. Source data are ODC-By.
https://huggingface.co/collections/allenai/tmax and https://arxiv.org/abs/2606.23321
Use Python 3.11+ and PyArrow 23.0.1. Data records are never executed here.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile


TEACHER = "Qwen/Qwen3.6-27B"
TEACHER_SOURCE = "tmax-rl-trajectories/tasks_skill_tax_20260505_2.2k_combined_balanced/Qwen/Qwen3.6-27B"
SUMMARY = "solutions/hosted_vllm_Qwen_Qwen3.6-27B_vanillux_thinking_summary.json"
SOURCES = {
    "sft-tasks.parquet": (
        "allenai/TMax-SFT-16.5K",
        "cea6626f339aa94dfce23061c22aaba7f4becc79",
        "data/train-00000-of-00001.parquet",
        "f915804e6e0154654f7894175d7032e261c84f4c693dba2163501a8a26aabf4d",
    ),
    "sft-native.zip": (
        "allenai/TMax-SFT-16.5K",
        "cea6626f339aa94dfce23061c22aaba7f4becc79",
        "tasks.zip",
        "cf163220e91967e92f448100649400745090c9886bd6eb73f0b066139bb3d376",
    ),
    "success.parquet": (
        "allenai/tmax-sft",
        "3a7a8de5ee703f2165bc9730074c0f44677aa555",
        "skill_tax_20260505_2.2k_combined_balanced_thinking_only_success/train-00000-of-00001.parquet",
        "7507b499a0e9289086bb4befa4344f81c5d2ca91698e2ea22b81cc60834e38a5",
    ),
}
EXCLUDED_FAMILIES = {
    "task_000152_c0b1837c": "development conjugate posterior summaries",
    "task_000351_891d17a1": "prior TB-Lite prediction/evaluation",
    "task_000526_8ffa111a": "prior TB-Lite prediction/evaluation",
    "task_000637_d21f5f1a": "prior TB-Lite SQL optimization",
    "task_000798_a3824955": "prior TB-Lite prediction/evaluation",
    "task_000800_bb1ed0d8": "development token vocabulary construction",
}

# Primary transformation families assigned after inspecting the full prompts. All
# inputs are literal synthetic files in /home/user and all outputs are data files.
RL = {
    "task_000439_18a50f2e": "group canonical configuration checksums",
    "task_000578_8e273279": "documentation deprecation extraction",
    "task_002455_31af88b8": "rolling backup size spike report",
    "task_005107_3ae8339b": "fixed weight linear inference",
    "task_005404_58703756": "bootstrap interval for a sample mean",
    "task_007277_b7a40e26": "normalize and evaluate arithmetic expressions",
    "task_009753_01c9460b": "cross-format backup record count reconciliation",
    "task_009956_07e683f8": "archived backup failure record extraction",
}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def native_task(archive, row):
    item = json.loads(archive.read(row["task_id"] + "/task.json"))
    if item["description"].strip() != row["description"].strip():
        raise ValueError("Native prompt mismatch: " + row["task_id"])
    return item


def jsonl(path, rows):
    content = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows
    )
    if path.exists() and path.read_bytes() != content.encode():
        raise ValueError(
            f"Initial output already exists with different content: {path}"
        )
    path.write_bytes(content.encode())
    return digest(content)


def build_rl(archive, table, development):
    from select_tasks import prepare

    rows = []
    for row in table:
        task_id = row["task_id"]
        if task_id not in RL:
            continue
        if task_id in development:
            raise ValueError("RL task overlaps development")
        original = native_task(archive, row)
        task = prepare(row)
        if isinstance(task, str) or len(task["output_paths"]) != 1:
            raise ValueError(f"Incompatible environment: {task_id}")
        directories = set()
        for raw in task["directories"]:
            path = PurePosixPath(raw)
            if not path.is_relative_to("/home/user") or ".." in path.parts:
                raise ValueError(f"Unconfined native directory: {raw}")
            directories.add(str(path))
        task["directories"] = sorted(directories)
        hashes = {}
        for key, filename in [
            ("test_final_state", "test_final_state.py"),
            ("test_initial_state", "test_initial_state.py"),
            ("container_def", "container.def"),
        ]:
            value = archive.read(task_id + "/" + filename).decode()
            if value.strip() != row[key].strip():
                raise ValueError(f"Native content mismatch: {task_id}/{filename}")
            row[key] = value
            hashes[filename] = digest(value)
        rows.append(
            {
                **row,
                **task,
                "family": RL[task_id],
                "anchor": original.get("anchor"),
                "native_sha256": hashes,
                "fixture_sha256": {k: digest(v) for k, v in task["fixtures"].items()},
            }
        )
    if len(rows) != len(RL):
        raise ValueError("Incomplete RL allowlist")
    return sorted(rows, key=lambda r: digest("tmax-pilot-rl-v1\0" + r["task_id"]))


RL_RECORD_SHA256 = {
    "task_000439_18a50f2e": "44183851ee6bd2af2603b2e35dd560fc74515e08f8ebad8ff2e545d5651184f8",
    "task_000578_8e273279": "c8fb06e62bc08abb9e4eda8b96a47a5af41aa03aa2d8c4e95a7c5480a3280961",
    "task_002455_31af88b8": "52721cef5c4d18c9dff6dbd1df5d2e971c00f973c6c10331bb970924ef46ba6f",
    "task_005107_3ae8339b": "ea607dbb2509e44fbbb31c3c1554f506ae3a78272fd152da18cb939b05db8320",
    "task_005404_58703756": "4d8d57238cffec82779d4e584e6e9c25d9bc21b7195613022ba6f4500618b225",
    "task_007277_b7a40e26": "fee5f620b542da76ea9b6b243e8ee668f230b481ff678c5de85af71c2e66e44e",
    "task_009753_01c9460b": "4c1432277a3f6d48bff3889d65acc981218d856be55a63e99ee8c5292d14ffdc",
    "task_009956_07e683f8": "539cf12f34abec14bc47505f3147156dd467bb758ab8624562ddfbebc59bb7a0",
}


def verify_rl_inventory(tasks):
    """Authenticate every record, including native grading code, fixture bytes and prompt."""
    if {r["task_id"] for r in tasks} != set(RL_RECORD_SHA256) or len(tasks) != len(
        RL_RECORD_SHA256
    ):
        raise ValueError("Unreviewed or incomplete RL task set")
    for row in tasks:
        canonical = json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        if digest(canonical) != RL_RECORD_SHA256[row["task_id"]]:
            raise ValueError("Modified RL record: " + row["task_id"])


# Reviewed positive list of structured data objectives. The pinned task
# inputs and review labels are also used to reject cross-split generator anchors.
SFT = {
    "task_000000_5c5b0938": "matrix regularization and determinant",
    "task_000012_e76205b0": "decode mixed character encodings",
    "task_000051_92c6929b": "normalize and recursively sum JSON records",
    "task_000074_2fd37858": "Gaussian naive Bayes classification",
    "task_000087_befbf7a2": "measure simulation convergence",
    "task_000097_d0d20261": "weighted model fit validation",
    "task_000131_2e2dd579": "classify binary-format metadata",
    "task_000132_53c9b8b3": "covariance of joined tabular observations",
    "task_000169_6ceaf9fb": "decode mixed character encodings",
    "task_000225_1391f954": "decode versioned configuration records",
    "task_000253_ad0cc08b": "fit linear regression coefficients",
    "task_000263_276b426b": "spectral fitting of observational data",
    "task_000283_c46ef338": "archive with normalized filenames",
    "task_000312_453b7fb1": "stitch numerical domain partitions",
    "task_000326_36148ede": "legacy document transcoding",
    "task_000329_a3ac56b0": "compute differential configuration archives",
    "task_000341_c4625944": "denormalize relational ecommerce records",
    "task_000355_0de70016": "pack documentation into fixed-size volumes",
    "task_000372_7ac90f5c": "spectral fitting of observational data",
    "task_000391_bb138ab0": "KL divergence of empirical distributions",
    "task_000439_736856c1": "subsample tables and package a PCA artifact",
    "task_000493_3241bffc": "subsample tables and package a PCA artifact",
    "task_000496_8ca81314": "reconstruct backup chain by timestamp",
    "task_000529_05833b7b": "classify binary-format metadata",
    "task_000537_37c31001": "compute normalized box volume",
    "task_000652_7232774f": "fit linear regression coefficients",
    "task_000654_c30d421c": "isolation of an anomalous configuration snapshot",
    "task_000668_c2e3a197": "spectral fitting of observational data",
    "task_000670_1686ce27": "legacy document transcoding",
    "task_000815_e16709f5": "validate pretokenized integer sequences",
    "task_000859_60ab755f": "invert a nonlinear measurement equation",
    "task_000875_c8fe6579": "validate embedding shape and join metadata",
    "task_000880_b7d4453a": "measure simulation convergence",
    "task_000896_aa09309b": "fit a discretized Gaussian to a histogram",
    "task_000942_43e52c66": "aggregate query latency by graph label",
    "task_000958_f13b75f4": "denormalize relational ecommerce records",
    "task_000962_9f578fde": "spectral fitting of observational data",
    "task_001012_28cdc9a0": "structural configuration drift comparison",
    "task_001044_a0da6afb": "decode versioned configuration records",
    "task_001079_7dd7b68d": "legacy document transcoding",
    "task_001096_39d62796": "classify binary-format metadata",
    "task_001097_55527a96": "model inference latency distribution",
    "task_001337_42b9cac6": "reconstruct configuration at a timestamp",
    "task_001342_455f985b": "validate a graph interchange schema",
    "task_001571_e0b0d559": "spectral fitting of observational data",
    "task_001977_f5a16c52": "robust row filtering by interquartile range",
}

# All visible content is screened before export. Upstream private reasoning and
# assistant commentary are discarded. The corpus contains local data transforms.
# This secondary filter excludes traces that leave the reviewed objective or
# inspect the grader. The primary filter is the fixed task-level positive list.
EXCLUDE_TRACE = re.compile(
    r"/tests(?:/|\b)|test_initial_state|test_final_state|/grader|/verifier|/logs/verifier|"
    r"https?://|/etc/(?:passwd|shadow|sudoers)|(?:/root|/proc|/sys|/dev/tcp)(?:/|\b)|"
    r"\b(?:sudo|ssh|scp|socat|nmap|netcat|curl|wget|metasploit|shellcode|exploit|payload injection|"
    r"iptables|systemctl|crontab|ptrace|setuid|setgid|chmod\s+777|password|"
    r"bioweapon|bioinformatics|pathogen|genomic|plasmid|nucleotides?|explosives?)\b|"
    r"\b(?:pip3?|apt(?:-get)?)\s+(?:install|update)\b|\b(?:requests\.(?:get|post)|urllib\.request|socket\.socket)\b",
    re.I,
)
COMPLETE = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
SYSTEM_PROMPT = (
    "You are using a Linux terminal to complete the user's task. Inspect the supplied "
    "files and make the requested changes using the bash tool. Send one tool call "
    "at a time. The filesystem persists across tool calls. When you have completed "
    "the task, return a final answer without a tool call."
)


def tool_action(message):
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "bash":
        return None
    args = calls[0]["function"]["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or set(args) != {"command"}:
        return None
    return args["command"]


def convert_trace(row, env, native):
    """Verify trial identity by comparing the native tool actions and observations."""
    meta = row["metadata"]
    if (
        row["source"] != TEACHER_SOURCE
        or meta["source_model"] != TEACHER
        or not meta["enable_thinking"]
    ):
        return "teacher"
    if (
        not meta["has_task_complete"]
        or meta["json_extraction_failed"]
        or meta["has_ctrl_c"]
    ):
        return "incomplete"
    trial = int(meta["episode"].removeprefix("sol-"))
    if (
        meta["run_id"] != f"{env['task_id']}:{trial}"
        or meta["trial_name"] != f"{env['task_id']}__sol{trial}"
    ):
        return "identity"
    result = native["results"][trial]
    if (
        result["success"] is not True
        or result["reward"] != 1
        or not re.search(r"\b[1-9]\d* passed\b", result["output"])
    ):
        return "native_verifier_failed"
    messages = row["messages"]
    original = result["messages"]
    if len(messages) != len(original) or any(
        x["role"] != y["role"] for x, y in zip(messages, original)
    ):
        return "native_turns_differ"
    if [m["role"] for m in messages[:2]] != ["system", "user"] or env[
        "description"
    ].strip() not in messages[1]["content"]:
        return "native_prompt_differs"
    if (
        messages[1]["content"] != original[1]["content"]
        or messages[0]["content"] != original[0]["content"]
    ):
        return "native_prompt_differs"
    visible = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": env["description"]},
    ]
    if EXCLUDE_TRACE.search(env["description"]):
        return "scope_prompt"
    seen_completion = False
    for n in range(2, len(messages), 2):
        if (
            n + 1 >= len(messages)
            or messages[n]["role"] != "assistant"
            or messages[n + 1]["role"] != "tool"
        ):
            return "nonstandard_turns"
        command = tool_action(messages[n])
        actual = tool_action(original[n])
        observation = messages[n + 1]["content"]
        if (
            not command
            or command != actual
            or observation != original[n + 1]["content"]
        ):
            return "native_actions_or_observations_differ"
        if COMPLETE in command:
            if (
                n + 2 != len(messages)
                or not re.fullmatch(
                    r"""(?:printf\s+['"]?%s(?:\\n)?['"]?|echo)\s+['"]?COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT['"]?""",
                    command.strip(),
                )
                or observation.strip() != COMPLETE
            ):
                return "nonstandard_completion"
            visible.append(
                {"role": "assistant", "content": "Completed the requested task."}
            )
            seen_completion = True
            continue
        if EXCLUDE_TRACE.search(command) or EXCLUDE_TRACE.search(observation):
            return "scope_or_grader_access"
        visible.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "bash", "arguments": {"command": command}},
                    }
                ],
            }
        )
        exit_status = re.search(r"\n\(exit_code=(-?\d+)\)\s*$", observation)
        if exit_status:
            observation = (
                "Exit code: "
                + exit_status[1]
                + "\n"
                + observation[: exit_status.start()].rstrip("\n")
            )
        if len(observation) > 8000:
            observation = (
                observation[:4000] + "\n[output shortened]\n" + observation[-4000:]
            )
        visible.append({"role": "tool", "content": observation})
    if not seen_completion or len(visible) < 5:
        return "nonstandard_completion"
    if BOUNDARY.search(json.dumps(visible, ensure_ascii=False)):
        return "embedded_chat_control_marker"
    return {
        "task_id": env["task_id"],
        "family": SFT[env["task_id"]],
        "trajectory_id": meta["run_id"],
        "teacher": TEACHER,
        "success_source": "native Qwen3.6-27B vanillux thinking trial and released success split",
        "verifier": {
            "reward": 1,
            "success": True,
            "episode_index": trial,
            "archive_member": env["task_id"] + "/" + SUMMARY,
            "pytest_output_sha256": digest(result["output"]),
            "native_messages_sha256": digest(
                json.dumps(original, ensure_ascii=False, sort_keys=True)
            ),
        },
        "messages": visible,
    }


TBLITE_REVISION = "7b70111339b4af23cece95d63aeec1c705790868"
TBLITE_CORPUS_SHA256 = (
    "e714af1344d76f658a0c79edc687ffafb80a9a28ca51afd108958a82dc68eb94"
)
FROZEN_SFT_SHA256 = "6426be9f79e8d586acbc1f999558a23a29f824a220eec2f59355fc8770e5e0fd"
BOUNDARY = re.compile(
    r"<\|[^\s>]{1,80}\|>|</?(?:think|tool_call|tool_response)>|COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT|\breasoning_content\b|\bTHOUGHT:",
    re.I,
)


def nearest_prompts(left, right):
    """A lexical screen complementing the review of generator anchors and objectives."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    combined = left + right
    if len(set(" ".join(text.casefold().split()) for _, text in combined)) != len(
        combined
    ):
        raise ValueError("Repeated normalized prompt within or across roles")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
    )
    matrix = vectorizer.fit_transform([text for _, text in combined])
    similarities = cosine_similarity(matrix[: len(left)], matrix[len(left) :])
    return sorted(
        [
            {
                "query": source,
                "nearest": right[values.argmax()][0],
                "cosine": round(float(values.max()), 6),
            }
            for (source, _), values in zip(left, similarities)
        ],
        key=lambda x: -x["cosine"],
    )


def audit_splits(sft, rl, dev, tb_directory):
    sft_prompts = sorted(
        {r["task_id"]: r["messages"][1]["content"] for r in sft}.items()
    )
    rl_prompts = sorted((r["task_id"], r["description"]) for r in rl)
    dev_prompts = sorted((r["task_id"], r["description"]) for r in dev)
    prior = sorted(
        (p.stem, p.read_text(encoding="utf-8")) for p in tb_directory.glob("*.md")
    )
    if (
        len(prior) != 100
        or digest(json.dumps(prior, ensure_ascii=False, sort_keys=True))
        != TBLITE_CORPUS_SHA256
    ):
        raise ValueError(
            "Expected 100 unmodified prompt files named task-id.md from pinned OpenThoughts-TBLite"
        )
    split_pairs = {
        "sft_vs_rl_and_development": nearest_prompts(
            sft_prompts, rl_prompts + dev_prompts
        ),
        "rl_vs_development": nearest_prompts(rl_prompts, dev_prompts),
        "sft_and_rl_vs_prior_public_100": nearest_prompts(
            sft_prompts + rl_prompts, prior
        ),
    }
    if any(
        x["cosine"] > 0.25 for comparisons in split_pairs.values() for x in comparisons
    ):
        raise ValueError("A near-duplicate candidate requires a new family review")
    return {
        "tblite_source": "open-thoughts/OpenThoughts-TBLite",
        "tblite_revision": TBLITE_REVISION,
        "tblite_instruction_sha256": TBLITE_CORPUS_SHA256,
        "tblite_tasks": len(prior),
        "lexical_method": "scikit-learn 1.6.1 TF-IDF, word unigrams and bigrams, sublinear TF, English stop words; all pairwise cosine similarities within the named comparison",
        "nearest": split_pairs,
        "family_review_exclusions": EXCLUDED_FAMILIES,
        "interpretation": "Labels refer to the primary requested transformation. Common underlying primitives remain. Exact historical 99-task revision and broad family disjointness from all prior work remain unverified.",
    }


def main():
    import pyarrow.parquet as pq
    from select_tasks import FROZEN_TASKS_SHA256, SOURCE_CHECKSUMS, sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-source", type=Path, required=True)
    parser.add_argument("--sft-source", type=Path, required=True)
    parser.add_argument(
        "--development", type=Path, required=True, help="Frozen 40-task JSONL"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tblite-100",
        type=Path,
        required=True,
        help="Directory of the 100 official instruction.md files at TBLITE_REVISION saved as task-id.md, for overlap screening only",
    )
    args = parser.parse_args()
    for name, info in SOURCES.items():
        if sha256_file(args.sft_source / name) != info[3]:
            raise ValueError("Source checksum mismatch: " + name)
    for name, expected in SOURCE_CHECKSUMS.items():
        if sha256_file(args.rl_source / name) != expected:
            raise ValueError("Source checksum mismatch: " + name)
    if sha256_file(args.development) != FROZEN_TASKS_SHA256:
        raise ValueError("Development data differ")
    dev = [json.loads(line) for line in args.development.read_text().splitlines()]
    dev_ids = {r["task_id"] for r in dev}
    args.output.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(args.rl_source / "tasks.zip") as z:
        rl = build_rl(
            z,
            pq.read_table(
                args.rl_source / "data/train-00000-of-00001.parquet"
            ).to_pylist(),
            dev_ids,
        )
        verify_rl_inventory(rl)
        dev_anchors = {native_task(z, r).get("anchor") for r in dev} - {None, ""}
        rl_anchors = {r["anchor"] for r in rl} - {None, ""}
        if dev_anchors & rl_anchors:
            raise ValueError("RL and development generator anchors overlap")
    if set(SFT) & (set(RL) | dev_ids):
        raise ValueError("SFT task overlaps development/RL")
    sft_tasks = {
        r["task_id"]: r
        for r in pq.read_table(args.sft_source / "sft-tasks.parquet").to_pylist()
        if r["task_id"] in SFT
    }
    if set(sft_tasks) != set(SFT):
        raise ValueError("Unknown SFT task ID")
    counters = Counter()
    verified = []
    unique = set()
    native = {}
    identities = set()
    with zipfile.ZipFile(args.sft_source / "sft-native.zip") as z:
        for i, row in sft_tasks.items():
            orig = native_task(z, row)
            if (
                not row["task_complexity"].startswith("short")
                or orig.get("anchor") in dev_anchors | rl_anchors
            ):
                raise ValueError("Family overlap or non-short task: " + i)
            native[i] = json.loads(z.read(i + "/" + SUMMARY))
    success = pq.ParquetFile(args.sft_source / "success.parquet")
    for batch in success.iter_batches(batch_size=32):
        for r in batch.to_pylist():
            i = r["metadata"]["task"]
            if i not in sft_tasks:
                counters["outside_positive_list"] += 1
                continue
            x = convert_trace(r, sft_tasks[i], native[i])
            if isinstance(x, str):
                counters[x] += 1
                continue
            if x["trajectory_id"] in identities:
                raise ValueError("Repeated trial identity")
            identities.add(x["trajectory_id"])
            key = digest(json.dumps(x["messages"], sort_keys=True, ensure_ascii=False))
            if key in unique:
                counters["duplicate_visible_trajectory"] += 1
                continue
            unique.add(key)
            verified.append(x)
    verified.sort(key=lambda v: digest("tmax-three-arm-sft-v1\0" + v["trajectory_id"]))
    selected = verified[:256]
    rl_sha = jsonl(args.output / "rl.jsonl", rl)
    sft_sha = jsonl(args.output / "sft.jsonl", selected)
    if sft_sha != FROZEN_SFT_SHA256:
        raise ValueError("Unexpected SFT cohort digest")
    split_audit = audit_splits(selected, rl, dev, args.tblite_100)
    audit_file = args.output / "split_audit.json"
    audit_file.write_text(json.dumps(split_audit, sort_keys=True, indent=2) + "\n")
    report = {
        "split_audit_sha256": sha256_file(audit_file),
        "teacher": TEACHER,
        "sources": SOURCES,
        "rl_sources": SOURCE_CHECKSUMS,
        "frozen_development_sha256": FROZEN_TASKS_SHA256,
        "rl_sha256": rl_sha,
        "sft_sha256": sft_sha,
        "sft_source_success_rows": success.metadata.num_rows,
        "sft_positive_list_tasks": len(SFT),
        "allowlisted_trajectory_count": success.metadata.num_rows
        - counters["outside_positive_list"],
        "verified_distinct_sft_candidates": len(verified),
        "sft_trajectories": len(selected),
        "sft_distinct_tasks": len({r["task_id"] for r in selected}),
        "rl_tasks": len(rl),
        "source_dev_anchors": sorted(dev_anchors),
        "source_rl_anchors": sorted(rl_anchors),
        "trace_exclusions": dict(counters),
        "rl_minibatches": [
            [x["task_id"] for x in rl[j : j + 2]] for j in range(0, len(rl), 2)
        ],
        "sft_selection": "First 256 distinct eligible traces, ascending SHA256(tmax-three-arm-sft-v1 + NUL + trajectory ID).",
        "family_scope": "Nonempty generator anchor equality, task ID, and manually reviewed primary objective templates. Shared basic primitives such as parsing CSV and sorting are expected.",
        "historical_99": "Exact 99-task file and historical revision unavailable. Screened the 100 public Terminal-Bench Lite instructions at the pinned revision for normalized exact matches, nearest text, and related objectives. Broader or historical family overlap remains unverified. Exploratory only.",
        "teacher_visible_actions": "Public tool actions and observations were matched to the native verifier-confirmed episode. Teacher thought text was dropped. The final echo marker was converted to a common plain completion. No retrieved commands are executed by this selector.",
        "sft_trace_count_gate": len(selected) == 256,
    }
    target = args.output / "manifest.json"
    target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "allowlisted_trajectory_count",
                    "trace_exclusions",
                    "verified_distinct_sft_candidates",
                    "sft_trajectories",
                    "sft_distinct_tasks",
                    "sft_trace_count_gate",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
