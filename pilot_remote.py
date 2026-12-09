"""Control privately staged GPU pilot jobs through an authenticated SSH connection."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import stat
import subprocess
import sys
import time


def ssh_args(cfg):
    return ["ssh", "-T", "-S", cfg["control_socket"], "-o", "BatchMode=yes", "-o",
            "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15"]


def ensure_tunnel(cfg):
    directory = Path(cfg["control_socket"]).parent
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError("Private control socket directory required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", cfg["ssh_host"]):
        raise ValueError("Invalid SSH endpoint")
    check = ssh_args(cfg) + ["-O", "check", cfg["ssh_host"]]
    if subprocess.run(check, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return
    # Clear only unconnected socket inodes inside this run's private directory.
    for raw in [cfg["control_socket"], *cfg["sockets"]]:
        path = Path(raw)
        if path.parent != directory:
            raise ValueError("Socket path outside private directory")
        if path.exists() or path.is_symlink():
            entry = path.lstat()
            if not stat.S_ISSOCK(entry.st_mode) or entry.st_uid != os.getuid():
                raise ValueError("Refusing to replace unrelated socket path")
            with socket.socket(socket.AF_UNIX) as probe:
                if probe.connect_ex(str(path)) == 0:
                    raise RuntimeError("An existing socket is already listening")
            path.unlink()
    if len(cfg["sockets"]) != 2 or len(cfg["remote_sockets"]) != 2:
        raise ValueError("The paired evaluation requires two distinct forwarding slots")
    args = ssh_args(cfg) + ["-M", "-N", "-o", "ExitOnForwardFailure=yes", "-o",
                            "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
    for local, remote in zip(cfg["sockets"], cfg["remote_sockets"]):
        args.extend(["-L", local + ":" + remote])
    with (directory / "ssh.log").open("ab") as log:
        child = subprocess.Popen(args + [cfg["ssh_host"]], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    for _ in range(40):
        if child.poll() is not None:
            raise RuntimeError("Managed SSH authentication or socket forwarding failed")
        if subprocess.run(check, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return
        time.sleep(0.5)
    child.terminate()
    raise TimeoutError("Managed SSH transport did not become ready")


def exchange(cfg, request, body=b""):
    ensure_tunnel(cfg)
    remote = " ".join(shlex.quote(x) for x in
                      [cfg.get("remote_python", "python3"), cfg["remote_helper"], cfg["remote_config"]])
    command = ssh_args(cfg) + [cfg["ssh_host"], remote]
    payload = json.dumps(request).encode() + b"\n" + body
    data = subprocess.check_output(command, input=payload, timeout=150)
    return json.loads(data)


def probe(path, expected):
    request = {"messages": [{"role": "user", "content": "Reply with the single word hello."}],
               "seed": 17, "max_new_tokens": 1}
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        try:
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(45)
                conn.connect(path)
                conn.sendall(json.dumps(request).encode() + b"\n")
                line = conn.makefile("rb").readline(1 << 20)
                reply = json.loads(line) if line else {}
            if not reply:  # The SSH endpoint is up while the remote model lazily loads.
                time.sleep(1)
                continue
            if (any(reply.get(k) != expected[k] for k in ("policy_id", "tokenizer_id"))
                    or reply.get("generated_tokens") != 1 or len(reply.get("response_ids", [])) != 1
                    or len(reply.get("prompt_ids", [])) != reply.get("prompt_tokens")):
                raise ValueError("Inference response has incorrect checkpoint identity or token provenance")
            return
        except (FileNotFoundError, ConnectionResetError, ConnectionRefusedError, BrokenPipeError, TimeoutError):
            time.sleep(1)
    raise TimeoutError("Model worker did not pass its one-token identity probe")


def tape_request(cfg, arm, batch, path, parent):
    frozen = Path(cfg["tape_root"]).resolve(strict=True)
    path = Path(path).resolve(strict=True)
    if frozen not in path.parents or path.name != "groups.jsonl" or path.stat().st_size > 96 << 20:
        raise ValueError("Tape must be a bounded groups.jsonl under the frozen experiment root")
    if not re.fullmatch(r"[0-9a-f]{64}", parent):
        raise ValueError("Invalid parent digest")
    ids = cfg["rl_task_ids"][2 * (batch - 1):2 * batch]
    body = path.read_bytes()
    groups = [json.loads(line) for line in body.splitlines()]
    if (len(ids) != 2 or [g["group_id"] for g in groups] != ids
            or any(g["policy_id"] != parent or len(g["attempts"]) != 4 for g in groups)):
        raise ValueError("Tape does not match its frozen native task pair and parent")
    return {"verb": "update", "arm": arm, "batch": batch, "parent": parent,
            "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}, body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    commands = parser.add_subparsers(dest="verb", required=True)
    for verb in ("initial", "identity", "workers", "inspect_workers", "update", "release_workers", "cleanup"):
        sub = commands.add_parser(verb)
        if verb in ("initial", "identity", "workers", "inspect_workers", "update"):
            sub.add_argument("arm", choices=("T0", "T1", "T2"))
        if verb in ("identity", "workers", "inspect_workers"):
            sub.add_argument("stage")
        if verb == "update":
            sub.add_argument("batch", type=int, choices=range(1, 5))
            sub.add_argument("tape", type=Path)
            sub.add_argument("parent")
    args = parser.parse_args()
    os.umask(0o077)
    if args.config.stat().st_uid != os.getuid() or args.config.stat().st_mode & 0o077:
        parser.error("Expected an owned private configuration file")
    cfg = json.loads(args.config.read_text())
    with args.config.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.verb == "update":
            request, body = tape_request(cfg, args.arm, args.batch, args.tape, args.parent)
            result = exchange(cfg, request, body)
            request["verb"] = "poll"
            deadline = time.monotonic() + 8 * 3600 + 600
            while result.get("status") == "running":
                if time.monotonic() > deadline:
                    raise TimeoutError("Remote update exceeded its supervision deadline")
                time.sleep(20)
                result = exchange(cfg, request)
        else:
            request = {k: v for k, v in vars(args).items() if k != "config"}
            result = exchange(cfg, request)
            if args.verb in ("workers", "inspect_workers"):
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    list(pool.map(lambda path: probe(path, result), cfg["sockets"]))
                result["sockets"] = cfg["sockets"]
        print(json.dumps(result))


if __name__ == "__main__":
    main()
