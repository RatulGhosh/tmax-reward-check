"""Fixed operations for a private pilot directory on a managed GPU host (Python 3.6+)."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


ARMS = ("T0", "T1", "T2")
MAX_TAPE = 96 << 20


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), delete=False) as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, str(path))


def invoke(args):
    return subprocess.check_output([str(x) for x in args], universal_newlines=True).strip()


def time_left(cfg, ceiling):
    # Allow the launcher and its TERM/KILL grace period to finish before the global cap.
    available = int(cfg["deadline_epoch"] - time.time()) - 20
    if available < 1:
        raise TimeoutError("Global pilot deadline reached")
    return min(available, ceiling)


def model_path(cfg, arm, stage):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if stage == "initial":
        if arm == "T0":
            return Path(cfg["base"])
        return Path(cfg["sft_runs"][arm]) / "artifacts/checkpoint"
    match = re.fullmatch(r"rl-([1-9][0-9]*)", stage)
    if not match or int(match.group(1)) > cfg["batches"]:
        raise ValueError("Unknown model stage")
    return Path(cfg["root"]) / arm / stage / "run/artifacts/checkpoint"


def identity(cfg, arm, stage):
    path = model_path(cfg, arm, stage)
    if arm == "T0" and stage == "initial":
        return cfg["base_identity"]
    state = read_json(path / "pilot_state.json")
    result = state["checkpoint"]
    if not re.fullmatch(r"[0-9a-f]{64}", result["policy_id"]) or result["tokenizer_id"] != cfg["base_identity"]["tokenizer_id"]:
        raise ValueError("Invalid checkpoint identity")
    if stage == "initial":
        if (state["parent"] != cfg["base_identity"] or state["stage"] != "sft"
                or state["method"] != {"T1": "dense", "T2": "lora"}[arm]
                or state["input_sha256"] != cfg["sft_sha256"]):
            raise ValueError("SFT checkpoint provenance mismatch")
    else:
        manifest = read_json(path.parents[2] / "manifest.json")
        if (state["stage"] != "grpo" or state["parent"]["policy_id"] != manifest["parent"]
                or state["input_sha256"] != manifest["sha256"]):
            raise ValueError("RL checkpoint provenance mismatch")
    return result


def inspect_container(name):
    exists = subprocess.call(["podman", "container", "exists", name])
    if exists == 1:
        return None
    if exists:
        raise RuntimeError("Container store is unavailable")
    return json.loads(invoke(["podman", "container", "inspect", name]))[0]


def owned_workers(cfg):
    found = []
    for index, gpu in enumerate(cfg["worker_gpus"]):
        for prefix, original in ((cfg["initial_prefix"], True), (cfg["worker_prefix"], False)):
            name = "{}-{}".format(prefix, gpu)
            entry = inspect_container(name)
            if not entry:
                continue
            mounts = {x["Destination"]: x["Source"] for x in entry["Mounts"]}
            control = str(Path(cfg["worker_control"]) / ("worker-%s" % gpu))
            worker_code = str(Path(cfg["inference_code"]) / "qwen_worker.py")
            if (entry["Image"].split(":")[-1] != cfg["image"].split(":")[-1]
                    or mounts.get("/ipc") != control or mounts.get("/worker/qwen_worker.py") != worker_code
                    or original and entry["Id"] != cfg["initial_ids"][index]):
                raise RuntimeError("Container ownership mismatch for requested worker")
            found.append((gpu, entry["Id"], mounts.get("/model"), entry["State"]["Running"]))
    return found


def release(cfg, workers):
    for _, container_id, _, _ in workers:
        invoke(["podman", "rm", "--force", container_id])
    if owned_workers(cfg):
        raise RuntimeError("Owned workers still present after release")


def workers(cfg, arm, stage, read_only=False):
    if not read_only:
        time_left(cfg, 3 * 3600)
    expected = identity(cfg, arm, stage)
    model = str(model_path(cfg, arm, stage))
    found = owned_workers(cfg)
    if len(found) == 2 and sorted(x[0] for x in found) == sorted(cfg["worker_gpus"]) and all(x[2] == model and x[3] for x in found):
        return expected
    if read_only:
        raise RuntimeError("Requested model is not on both owned workers")
    wall_seconds = time_left(cfg, 3 * 3600)
    release(cfg, found)
    env = dict(os.environ, TMAX_PILOT_TOKENS="1", WORKER_WALL_TIME=str(wall_seconds) + "s",
               WORKER_NAME_PREFIX=cfg["worker_prefix"])
    launch = ["/bin/bash", str(Path(cfg["inference_code"]) / "launch_workers.sh"), cfg["worker_control"],
              model, cfg["image"], cfg["image_digest"]] + [str(x) for x in cfg["worker_gpus"]]
    try:
        subprocess.check_call(launch, env=env, stdout=sys.stderr)
        installed = owned_workers(cfg)
        if len(installed) != 2 or not all(x[2] == model and x[3] for x in installed):
            raise RuntimeError("Incomplete worker installation")
    except Exception:
        release(cfg, owned_workers(cfg))
        raise
    return expected


def receive_tape(directory, size, expected, parent, tokenizer):
    if type(size) is not int or not 1 <= size <= MAX_TAPE or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid tape envelope")
    with tempfile.NamedTemporaryFile(dir=str(directory), delete=False) as out:
        temp = Path(out.name)
        try:
            digest, remaining = hashlib.sha256(), size
            while remaining:
                data = sys.stdin.buffer.read(min(1 << 20, remaining))
                if not data:
                    raise ValueError("Incomplete tape upload")
                out.write(data)
                digest.update(data)
                remaining -= len(data)
            out.flush()
            if sys.stdin.buffer.read(1) or digest.hexdigest() != expected:
                raise ValueError("Tape size or hash mismatch")
            with temp.open() as stream:
                groups = [json.loads(line) for line in stream]
            if len(groups) != 2 or len({x["group_id"] for x in groups}) != 2 or any(
                    x.get("policy_id") != parent or x.get("tokenizer_id") != tokenizer
                    or len(x["attempts"]) != 4 for x in groups):
                raise ValueError("Invalid two-group on-policy tape")
            target = directory / "groups.jsonl"
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                    raise ValueError("Different tape was already accepted for this slot")
            else:
                os.chmod(str(temp), 0o400)
                os.replace(str(temp), str(target))
        finally:
            if temp.exists():
                temp.unlink()


def supervise(cfg, arm, batch):
    stage = "rl-%s" % batch
    job = model_path(cfg, arm, stage).parents[2]
    manifest = read_json(job / "manifest.json")
    with (job / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (job / "exit.json").exists():
            return
        if (job / "cancelled").exists():
            atomic_json(job / "exit.json", {"exit": 130})
            return
        if (job / "run").exists():
            raise RuntimeError("Interrupted run requires review before another update")
        parent = "initial" if batch == 1 else "rl-%s" % (batch - 1)
        source = model_path(cfg, arm, parent)
        if identity(cfg, arm, parent)["policy_id"] != manifest["parent"]:
            raise RuntimeError("The requested parent changed")
        code = Path(cfg["trainer_code"])
        args = ["/bin/bash", code / "pilot_launch.sh", job / "run", source, job / "data", code,
                cfg["image"], cfg["image_digest"], cfg["training_gpu"], "--", "/code/pilot_train.py",
                "grpo", "--model", "/model", "--output", "/scratch/output/checkpoint",
                "--groups", "/data/groups.jsonl", "--seed", "17", "--lr", "1e-6", "--max-context", "16384",
                "--attempts-per-group", "4"]
        seconds = time_left(cfg, 8 * 3600)
        env = dict(os.environ, PILOT_SCRATCH_GIB="80", PILOT_AS_GIB="192", PILOT_SECONDS=str(seconds),
                   PILOT_CORES="8", PILOT_THREADS="128")
        launcher = subprocess.Popen([str(x) for x in args], env=env, start_new_session=True)
        deadline = time.monotonic() + seconds
        while launcher.poll() is None:
            if (job / "cancelled").exists() or time.monotonic() >= deadline:
                try:
                    os.killpg(launcher.pid, signal.SIGTERM)
                    launcher.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(launcher.pid, signal.SIGKILL)
                    launcher.wait()
                except ProcessLookupError:
                    launcher.wait()
                break
            time.sleep(1)
        atomic_json(job / "exit.json", {"exit": launcher.wait()})


def update(config_path, cfg, req):
    arm, batch, wanted = req["arm"], req["batch"], req["parent"]
    if type(batch) is not int or not 1 <= batch <= cfg["batches"]:
        raise ValueError("Invalid batch")
    parent_stage = "initial" if batch == 1 else "rl-%s" % (batch - 1)
    parent = identity(cfg, arm, parent_stage)
    if wanted != parent["policy_id"]:
        raise ValueError("Requested parent differs from lineage")
    stage = "rl-%s" % batch
    path = model_path(cfg, arm, stage)
    job = path.parents[2]
    if req["verb"] == "update":
        time_left(cfg, 8 * 3600)
    job.mkdir(parents=True, exist_ok=True)
    data = job / "data"
    data.mkdir(exist_ok=True)
    manifest = {"parent": wanted, "arm": arm, "batch": batch, "sha256": req["sha256"]}
    if (job / "manifest.json").exists() and read_json(job / "manifest.json") != manifest:
        raise ValueError("Requested tape differs from the existing slot")
    if req["verb"] == "update":
        receive_tape(data, req["size"], req["sha256"], wanted, parent["tokenizer_id"])
        atomic_json(job / "manifest.json", manifest)
    elif not (job / "manifest.json").exists():
        raise RuntimeError("No accepted update to poll")
    if (job / "cancelled").exists():
        raise RuntimeError("Update had been cancelled")
    if (job / "exit.json").exists():
        if read_json(job / "exit.json")["exit"]:
            raise RuntimeError("Update exited unsuccessfully; see its private run log")
        state = read_json(path / "pilot_state.json")
        return dict(identity(cfg, arm, stage), state=state, status="ready")
    if req["verb"] == "update":
        # The supervisor lock serializes concurrent requests and reattachment.
        with (job / "supervisor.log").open("ab") as log:
            subprocess.Popen([sys.executable, __file__, config_path, "_supervise", arm, str(batch)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, close_fds=True)
    return {"status": "running"}


def cleanup_updates(cfg):
    jobs = []
    for arm in ARMS:
        for batch in range(1, cfg["batches"] + 1):
            job = model_path(cfg, arm, "rl-%s" % batch).parents[2]
            if (job / "manifest.json").is_file() and not (job / "exit.json").is_file():
                (job / "cancelled").touch()
                jobs.append(job)
    if not jobs:
        return
    until = time.monotonic() + 20
    while time.monotonic() < until and any(not (job / "exit.json").is_file() for job in jobs):
        time.sleep(0.5)
    # Clean up a container if its supervisor or Podman client was interrupted.
    expected = {str(job / "data") for job in jobs}
    for cid in invoke(["podman", "ps", "-aq", "--filter", "name=^pilot-run-"]).splitlines():
        entry = inspect_container(cid)
        if not entry:
            continue
        mounts = {x["Destination"]: x["Source"] for x in entry["Mounts"]}
        if mounts.get("/data") in expected:
            if (entry["Image"].split(":")[-1] != cfg["image"].split(":")[-1]
                    or mounts.get("/code") != cfg["trainer_code"]):
                raise RuntimeError("Interrupted trainer ownership mismatch")
            invoke(["podman", "rm", "--force", entry["Id"]])
    for job in jobs:
        scratch = job / "run/fs"
        if scratch.exists() and subprocess.call(["mountpoint", "-q", str(scratch)]) == 0:
            invoke(["fusermount3", "-u", scratch])
        with (job / "supervisor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not (job / "exit.json").exists():
                atomic_json(job / "exit.json", {"exit": 130})


def main():
    os.umask(0o077)
    config_path = sys.argv[1]
    cfg = read_json(config_path)
    root = Path(cfg["root"])
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Expected private, owned controller directory")
    os.environ.update(CONTAINERS_STORAGE_CONF=cfg["podman_storage"], XDG_RUNTIME_DIR=cfg["xdg_runtime"])
    if len(sys.argv) > 2 and sys.argv[2] == "_supervise":
        try:
            supervise(cfg, sys.argv[3], int(sys.argv[4]))
        except Exception:
            job = model_path(cfg, sys.argv[3], "rl-" + sys.argv[4]).parents[2]
            if not (job / "exit.json").exists():
                atomic_json(job / "exit.json", {"exit": 1})
            raise
        return
    req = json.loads(sys.stdin.buffer.readline(8192))
    op = req["verb"]
    with (root / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if op == "initial":
            arm = req["arm"]
            path = model_path(cfg, arm, "initial")
            if arm != "T0":
                run = Path(cfg["sft_runs"][arm])
                exit_file = run.with_name(run.name + ".exit")
                if not exit_file.exists():
                    return {"status": "running"}
                if exit_file.read_text().strip() != "0" or not path.is_dir():
                    raise RuntimeError("SFT run failed")
            return dict(identity(cfg, arm, "initial"), status="ready")
        if op == "identity":
            return identity(cfg, req["arm"], req["stage"])
        if op in ("workers", "inspect_workers"):
            return workers(cfg, req["arm"], req["stage"], read_only=op == "inspect_workers")
        if op in ("release_workers", "cleanup"):
            release(cfg, owned_workers(cfg))
            if op == "cleanup":
                cleanup_updates(cfg)
            return {"status": "released"}
        if op in ("update", "poll"):
            return update(config_path, cfg, req)
        raise ValueError("Unknown host operation")


if __name__ == "__main__":
    response = main()
    if response is not None:
        print(json.dumps(response))
