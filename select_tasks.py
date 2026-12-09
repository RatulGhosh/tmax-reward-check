"""Freeze a development-only subset of public TMax-15K before model sampling.

Download and reproduce the frozen sample with Python 3.11+ and PyArrow 23.0.1:
  python select_tasks.py --download --source-dir public-source --output-dir data

Source: Allen Institute for AI, TMax-15K, https://huggingface.co/datasets/allenai/TMax-15K
Licensed under ODC-By (https://opendatacommons.org/licenses/by/1-0/).
Ivison et al., TMax: A simple recipe for terminal agents, https://arxiv.org/abs/2606.23321.
The generated data and native tests retain their source attribution.
"""

import argparse
import ast
import re
import hashlib
import json
import zipfile
import shlex
import tempfile
import shutil
import urllib.request
from pathlib import Path, PurePosixPath
import pyarrow.parquet as pq

REVISION = "e3ded940596cc611c9815684ba51a7e8ee0cffc9"
SALT = "tmax-reward-dev40-v1"
SOURCE_CHECKSUMS = {
    "data/train-00000-of-00001.parquet": "beae9012dbdc456970bc5a277ae6cf0d2d0bd4fd4ca717682a5a5748ba99eb0a",
    "tasks.zip": "59e2efd8785d68214f4f8f61c383ef806dff9778d965af5d13cf45f02e3dc106",
}
FROZEN_TASKS_SHA256 = "05ce76ffb0128202c40c67fede7d2372049e2e65c0339ab4ce96dd93aa486ad0"


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve_sources(source_dir, download):
    for name, expected in SOURCE_CHECKSUMS.items():
        path = source_dir / name
        if path.is_file() and sha256_file(path) == expected:
            continue
        if path.exists():
            raise ValueError(f"Source checksum mismatch: {path}")
        if not download:
            raise FileNotFoundError(
                f"Missing {path}; use --download to fetch the pinned public release"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/allenai/TMax-15K/resolve/{REVISION}/{name}"
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response, pending.open(
                "wb"
            ) as output:
                shutil.copyfileobj(response, output)
            if sha256_file(pending) != expected:
                raise ValueError(f"Downloaded source checksum mismatch: {name}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def eligible(row):
    return (
        row["domain"]
        in {"data_processing", "data_querying", "file_operations", "data_science"}
        and row["task_complexity"].startswith("short task")
        and row["language"] in {"Bash", "Python", "any (model's choice)"}
        and row["command_complexity"].startswith(("bash-only", "bash and code"))
        and row["scenario"]
        in {
            "data analyst processing CSV files",
            "data engineer building ETL pipelines",
            "researcher organizing datasets",
            "machine learning engineer preparing training data",
            "data scientist cleaning datasets",
            "developer organizing project files",
            "technical writer organizing documentation",
            "localization engineer updating translations",
        }
        and re.search(r"\b(csv|jsonl?|tsv)\b", row["description"], re.I)
        and not re.search(
            r"\b(encrypt(?:ion|ed)?|secret|password|authentication|malware|attack|adversar\w+|sqli|exploit\w*|vulnerab\w*|remote|network|http|https|crontab|cron|server|daemon|api|service|ssh|credential\w*|binary|sandbox|openssl|pcap|ports?|fuzz\w*|xss|bypass|privilege\w*|database server|apache|gunicorn|redis|docker|gcc|rust|cargo|tcp|socket\w*)\b",
            row["description"] + " " + row["primitive_skills"],
            re.I,
        )
    )


FILE_PATH_PATTERN = r"/home/user/[a-zA-Z0-9_][a-zA-Z0-9._/-]*"
DELIMITER_PATTERN = r'(?P<q>[\x27"]?)(?P<end>[A-Z][A-Z_0-9]*)(?P=q)'
HEREDOC_HEADERS = [
    re.compile(
        "cat\\s+<<\\s*"
        + DELIMITER_PATTERN
        + r'\s*>\s*[\x27"]?(?P<path>'
        + FILE_PATH_PATTERN
        + r')[\x27"]?'
    ),
    re.compile(
        r'cat\s*>\s*[\x27"]?(?P<path>'
        + FILE_PATH_PATTERN
        + r')[\x27"]?\s*<<\s*'
        + DELIMITER_PATTERN
    ),
]
DATA_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".yml",
    ".yaml",
    ".txt",
    ".md",
    ".ini",
    ".log",
    ".dat",
    ".xml",
    ".fasta",
    ".cfg",
    ".ndjson",
}
EXPECTED_MODULES = {
    "os",
    "sys",
    "pathlib",
    "csv",
    "json",
    "re",
    "math",
    "time",
    "datetime",
    "collections",
    "itertools",
    "io",
    "shutil",
    "statistics",
    "string",
    "hashlib",
    "base64",
    "copy",
    "pytest",
    "tempfile",
    "decimal",
    "random",
    "fractions",
    "functools",
    "operator",
    "typing",
    "glob",
    "textwrap",
    "unicodedata",
    "xml",
    "builtins",
    "pickle",
    "pandas",
    "numpy",
    "sklearn",
}


def prepare(row):
    definition = row["container_def"]
    tests = row["test_initial_state"] + "\n" + row["test_final_state"]
    if (
        "%files" in definition
        or "subprocess" in tests
        or re.search(
            r"\b(os\.system|os\.popen|eval\s*\(|exec\s*\(|pickle\.load|import_module|__import__)\b",
            tests,
        )
    ):
        return "nonliteral_setup_or_exec"
    fixture = {}
    directories = {"/home/user"}
    lines = definition.split("%post\n", 1)
    if len(lines) != 2:
        return "def_format"
    lines = lines[1].splitlines(keepends=True)
    line_index = 0
    while line_index < len(lines):
        line = lines[line_index].strip()
        line_index += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith("%"):
            break
        header = next(
            (
                match
                for pattern in HEREDOC_HEADERS
                if (match := pattern.fullmatch(line))
            ),
            None,
        )
        if header:
            path = header["path"]
            block = []
            if (
                ".." in PurePosixPath(path).parts
                or PurePosixPath(path).suffix.lower() not in DATA_EXTENSIONS
            ):
                return "nondataset_fixture"
            while (
                line_index < len(lines)
                and lines[line_index].rstrip("\n") != header["end"]
            ):
                block.append(lines[line_index])
                line_index += 1
            if line_index == len(lines):
                return "unterminated"
            line_index += 1
            content = "".join(block)
            if not header["q"] and re.search(r"[$`\\]", content):
                return "interpolated"
            if path in fixture:
                return "reassigned"
            fixture[path] = content
            continue
        if line.startswith(
            (
                "export DEBIAN_FRONTEND=",
                "apt-get ",
                "apt ",
                "pip install ",
                "pip3 install ",
                "python3 -m pip install ",
                "chmod ",
                "chown ",
                "groupadd ",
                "useradd ",
                "set -",
            )
        ):
            continue
        if line.startswith("mkdir "):
            created_directories = [s for s in shlex.split(line)[1:] if s != "-p"]
            if not all(
                s == "/home/user" or re.fullmatch(FILE_PATH_PATTERN, s)
                for s in created_directories
            ):
                return "external_dir"
            directories.update(created_directories)
            continue
        return "other_setup"
    if not fixture:
        return "no_fixture"
    if sum(map(len, fixture.values())) > 32000:
        return "long_fixture"
    trees = []
    try:
        trees = [
            ast.parse(row["test_initial_state"]),
            ast.parse(row["test_final_state"]),
        ]
    except SyntaxError:
        return "parse_error"
    for tree in trees:
        imports = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            node.module.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        if not imports <= EXPECTED_MODULES:
            return "other_import"
    strings = [
        node.value
        for node in ast.walk(trees[1])
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    if any(
        s.startswith(("/app/", "/workspace/", "/data/", "/tmp/", "/root/", "/mnt/"))
        and not " " in s
        for s in strings
    ):
        return "external_verifier_path"
    paths = sorted(
        {
            s
            for s in strings
            if re.fullmatch(FILE_PATH_PATTERN, s) and s not in directories
        }
    )
    output = sorted(set(paths) - set(fixture))
    if (
        not output
        or len(output) > 3
        or not all(PurePosixPath(s).suffix.lower() in DATA_EXTENSIONS for s in output)
    ):
        return "nondata_output"
    for tree in trees:
        if not any(
            isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
            for node in tree.body
        ):
            return "no_native_tests"
    return dict(
        fixtures=fixture,
        input_paths=sorted(fixture),
        output_paths=output,
        directories=sorted(directories),
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source-dir", type=Path, required=True)
    args.add_argument("--output-dir", type=Path, required=True)
    args.add_argument(
        "--download",
        action="store_true",
        help="Fetch any missing pinned public source files.",
    )
    options = args.parse_args()
    resolve_sources(options.source_dir, options.download)
    parquet_path = options.source_dir / "data/train-00000-of-00001.parquet"
    archive_path = options.source_dir / "tasks.zip"
    out = options.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(parquet_path).to_pylist()
    candidates = sorted(
        (row for row in rows if eligible(row)),
        key=lambda row: hashlib.sha256(
            (SALT + "\0" + row["task_id"]).encode()
        ).digest(),
    )
    selected = []
    eligible_count = 0
    with zipfile.ZipFile(archive_path) as archive:
        for row in candidates:
            task = prepare(row)
            if isinstance(task, str) or len(task["output_paths"]) != 1:
                continue
            if re.search(
                r"pandas|sklearn|numpy|benchmark|latency|shutil.which|which\(",
                row["test_initial_state"] + "\n" + row["test_final_state"],
            ):
                continue
            if re.search(
                r"\b(jq|sqlite3?|cypher|gawk|sudo|benchmark|latency|bioinformatics|dna|genom\w*)\b",
                row["description"],
                re.I,
            ):
                continue
            if PurePosixPath(task["output_paths"][0]).name not in row["description"]:
                continue
            eligible_count += 1
            if len(selected) >= 40:
                continue
            task_id = row["task_id"]
            native_sha = {}
            for field, rel in (
                ("test_initial_state", "test_initial_state.py"),
                ("test_final_state", "test_final_state.py"),
                ("container_def", "container.def"),
            ):
                native = archive.read(task_id + "/" + rel)
                if native.decode().strip() != row[field].strip():
                    raise ValueError(
                        f"Different native file in ZIP and Parquet: {task_id}/{rel}"
                    )
                row[field] = native.decode()
                native_sha[rel] = hashlib.sha256(native).hexdigest()
            original_row = json.loads(archive.read(task_id + "/task.json"))
            if original_row["description"].strip() != row["description"].strip():
                raise ValueError(f"Prompt differs: {task_id}")
            task["native_sha256"] = native_sha
            task["fixture_sha256"] = {
                name: hashlib.sha256(content.encode()).hexdigest()
                for name, content in task["fixtures"].items()
            }
            selected.append({**row, **task})
    if len(selected) != 40:
        raise ValueError(f"Need 40 tasks: only found {len(selected)}")
    output = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in selected
    ).encode()
    if hashlib.sha256(output).hexdigest() != FROZEN_TASKS_SHA256:
        raise ValueError("Selection differs from the preregistered 40-task cohort")
    output_file = out / "tasks.jsonl"
    if output_file.exists() and output_file.read_bytes() != output:
        raise ValueError("An existing manifest differs, refusing to replace it.")
    output_file.write_bytes(output)
    manifest = {
        "dataset": "allenai/TMax-15K",
        "revision": REVISION,
        "original_split": "train",
        "designated_split": "development",
        "source_url": "https://huggingface.co/datasets/allenai/TMax-15K/tree/"
        + REVISION,
        "license": "ODC-By",
        "source_row_count": len(rows),
        "candidate_count": eligible_count,
        "rank_rule": "ascending sha256('tmax-reward-dev40-v1' + NUL + task_id), first 40 eligible",
        "selection": "Short structured text/data tasks in benign data-processing scenarios. Self-contained static literal inputs under /home/user, one explicitly named data-file output, native stdlib/pytest read-only grading without subprocesses or external fixture files. Selector freezes membership without any student outputs or task pass rates.",
        "tasks_sha256": hashlib.sha256(output).hexdigest(),
        "task_ids": [row["task_id"] for row in selected],
        "source_file_sha256": {},
    }
    for path in (parquet_path, archive_path):
        with path.open("rb") as f:
            manifest["source_file_sha256"][path.suffix] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        "candidate count",
        eligible_count,
        "selected",
        len(selected),
        "sha256",
        manifest["tasks_sha256"],
    )


if __name__ == "__main__":
    main()
