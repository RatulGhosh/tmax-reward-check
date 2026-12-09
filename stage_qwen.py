"""Stage the published frozen model on a connected host, then verify its files."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
FILES = (
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
    "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
)
CURL = [
    "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
    "--connect-timeout", "15", "--max-time", "1200",
]


def fetch(name, entry, destination):
    partial = destination / (name + ".part")
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    subprocess.run([*CURL, "--output", str(partial), url], check=True)
    size = partial.stat().st_size
    if size != entry["size"]:
        raise ValueError(f"Unexpected size for {name}: {size}")
    if entry.get("lfs"):
        digest = hashlib.sha256()
        expected = entry["lfs"]["oid"]
        algorithm = "sha256"
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode())
        expected = entry["oid"]
        algorithm = "git-blob-sha1"
    with partial.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Published hash mismatch for {name}")
    partial.chmod(0o400)
    partial.rename(destination / name)
    print("VERIFIED", name, size, flush=True)
    return {"path": name, "bytes": size, "algorithm": algorithm, "hash": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="Existing storage directory with 9 GB available")
    args = parser.parse_args()
    os.umask(0o077)
    url = f"https://huggingface.co/api/models/{MODEL}/tree/{REVISION}"
    listing = json.loads(subprocess.check_output([*CURL, url]))
    catalog = {item["path"]: item for item in listing if item["type"] == "file"}
    run_dir = Path(tempfile.mkdtemp(prefix="tmax-qwen3-4b-", dir=args.parent))
    destination = run_dir / "Qwen3-4B"
    destination.mkdir(mode=0o700)
    print("STAGING", destination, flush=True)
    ordered = sorted(FILES, key=lambda item: -catalog[item]["size"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(lambda name: fetch(name, catalog[name], destination), ordered))
    index = json.loads((destination / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != {n for n in FILES if n.endswith(".safetensors")}:
        raise ValueError("Weight index does not match the staged shards")
    manifest = {
        "repository": MODEL, "revision": REVISION, "files": records,
        "total_bytes": sum(record["bytes"] for record in records),
    }
    receipt = run_dir / "verified-model-manifest.json"
    with receipt.open("x") as handle:
        json.dump(manifest, handle, indent=2)
    receipt.chmod(0o400)
    print("COMPLETE", destination, manifest["total_bytes"])


if __name__ == "__main__":
    main()
