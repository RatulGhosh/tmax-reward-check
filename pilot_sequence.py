"""Resume the frozen, single-seed three-arm file-transformation pilot."""

import argparse
from datetime import datetime, timezone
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

from pilot_collect import DEV_SHA256, inference_disconnect
from pilot_report import compare, load_summary


ARMS = ("T0", "T1", "T2")
RL_SHA256 = "d0ff60a6676cb98826204cc9bcc943a457d73128bd9270001e24b03f9ed52765"
SFT_SHA256 = "6426be9f79e8d586acbc1f999558a23a29f824a220eec2f59355fc8770e5e0fd"
ENCODED_SHA256 = "b12ab3526077c1485395fcf34594160fb66fa9cb28d507ea009d7615373d7842"
CODE = Path(__file__).resolve().parent


class TransportUnavailable(Exception):
    pass


class UserAuthenticationRequired(Exception):
    pass


def write_json(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(value, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def identity(record):
    ids = {key: record.get(key) for key in ("policy_id", "tokenizer_id")}
    if any(not isinstance(x, str) or not re.fullmatch(r"[0-9a-f]{64}", x) for x in ids.values()):
        raise ValueError("Incomplete checkpoint identity")
    return ids


def collection_name(arm, phase, batch):
    return f"{arm}-batch-{batch+1}" if phase == "train" else f"{arm}-{phase}"


def scored_files(directory, checkpoint, image, tasks, batch):
    contract = directory / "collection.json"
    if read_json(contract) != {**checkpoint, "paired_seed": 17, "batch": batch or 0,
                               "mode": "development" if batch is None else "train",
                               "tasks_sha256": DEV_SHA256 if batch is None else RL_SHA256, "image": image}:
        raise ValueError("Recovery requires the identical collection contract")
    files = {"collection.json": sha256(contract)}
    for path in sorted((directory / "results").glob("*.json")):
        row = read_json(path)
        job = row["job"]
        if type(job) is not int or not 1 <= job <= len(tasks)*4:
            raise ValueError(f"Invalid saved job in {path.name}")
        task, attempt = tasks[(job-1)//4], (job-1)%4+1
        stem = f"{job:03d}-{task}-{attempt}"
        event_name = row["event_file"]
        if (path.name != stem + ".json" or (row["task_id"], row["attempt"]) != (task, attempt) or
                row["status"] != "scored" or type(row["reward"]) is not int or row["reward"] not in (0, 1) or
                Path(event_name).name != event_name or not event_name.startswith(stem+"-")):
            raise ValueError(f"Invalid saved native score in {path.name}")
        files["results/"+path.name] = sha256(path)
        files["events/"+event_name] = sha256(directory / "events" / event_name)
    return files


def preserve_scored(receipt, directory, checkpoint, image, tasks, batch):
    files = scored_files(directory, checkpoint, image, tasks, batch)
    if receipt.exists() and any(files.get(k) != v for k, v in read_json(receipt).items()):
        raise ValueError("A previously complete native score or transcript changed")
    write_json(receipt, files)


def check_legacy_failure(directory):
    """Earlier collectors signaled all missing native scores through exit code 1."""
    log = directory / "collector.log"
    if not log.exists():
        return
    with log.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 8192))
        lines = f.read().decode(errors="replace").splitlines()
    if not lines:
        return
    marker = re.fullmatch(r"RuntimeError: Missing native scores after retries for jobs: (\[[\d, ]+\])", lines[-1])
    if not marker:
        return
    for job in json.loads(marker[1]):
        prefix = f"{job:03d}-"
        if any((directory / "results").glob(prefix+"*.json")):
            continue
        entries = sorted((directory / "errors").glob(prefix+"*.json"), key=lambda p:p.stat().st_mtime_ns)
        if not entries or not all(inference_disconnect(read_json(p)) for p in entries[-3:]):
            raise RuntimeError("An incomplete prior collection contains a non-transport failure")


def check_summary(path, known, image, dev, training, batch):
    s = read_json(path)
    expected = {"paired_seed": 17, "image": image, "batch": batch or 0, **known}
    if batch is None:
        expected.update(mode="development", tasks_sha256=DEV_SHA256)
        tasks = dev
    else:
        expected.update(mode="train", tasks_sha256=RL_SHA256)
        tasks = training[2*batch:2*batch+2]
    scores = s["successes_per_task"]
    if (any(s.get(k) != v for k, v in expected.items()) or set(scores) != set(tasks) or
            s["n_groups"] != len(tasks) or s["attempts"] != 4*len(tasks) or
            any(type(n) is not int or not 0 <= n <= 4 for n in scores.values()) or
            sum(scores.values()) != s["successes"] or s["mixed_groups"] != sum(0 < n < 4 for n in scores.values())):
        raise ValueError(f"Checkpoint, tasks, seed, or scores disagree with {path}")
    if batch is not None:
        tape = [json.loads(l) for l in (path.parent / "groups.jsonl").read_bytes().splitlines()]
        if [g["group_id"] for g in tape] != tasks:
            raise ValueError("Tape does not contain the fixed task pair in order")
        for task, g in zip(tasks, tape):
            attempts = g["attempts"]
            if (identity(g) != known or len(attempts) != 4 or len({a["attempt_id"] for a in attempts}) != 4 or
                    any(a["reward"] not in (0, 1) for a in attempts) or sum(a["reward"] for a in attempts) != scores[task]):
                raise ValueError("Tape disagrees with the scored collection")
    return s


def run_sequence(root, image, dev, training, remote, collect, wait_t0, tick):
    runtime = root / "runtime" / "sequence"
    runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
    known, before, after, updates = {}, [], [], []

    def progress(action, arm=None, stage=None):
        write_json(runtime / "current.json", {"action": action, "arm": arm, "stage": stage,
                   "utc": datetime.now(timezone.utc).isoformat()})

    def serve(arm, stage, phase, batch=None):
        tick()
        checkpoint = known[(arm, stage)]
        path = root / collection_name(arm, phase, batch) / "summary.json"
        receipt = runtime / (path.parent.name + "-preserved.json")
        tasks = dev if batch is None else training[2*batch:2*batch+2]
        if path.exists() and receipt.exists():
            preserve_scored(receipt, path.parent, checkpoint, image, tasks, batch)
        if not path.exists():
            recovery = None
            if arm == "T0" and phase == "pre":
                progress("adopting baseline evaluation", arm, stage)
                if wait_t0() is False and not path.exists():
                    recovery = runtime / "T0-pre-recovery.json"
                    files = scored_files(path.parent, checkpoint, image, dev, None)
                    if recovery.exists():
                        prior = read_json(recovery)
                        if any(files.get(k) != v for k, v in prior["preserved"].items()):
                            raise ValueError("An adopted baseline score or transcript changed after recovery")
                    else:
                        prior = {"attempts": 0}
                    if prior["attempts"] >= 2:
                        raise RuntimeError("Baseline exceeded its two bounded recovery invocations")
            if recovery is not None or (arm, phase) != ("T0","pre"):
                progress(f"collecting {phase} episodes", arm, stage)
                if receipt.exists() or (path.parent / "collection.json").exists():
                    preserve_scored(receipt, path.parent, checkpoint, image, tasks, batch)
                handles = remote("workers", arm, stage)
                if identity(handles) != checkpoint or len(set(handles["sockets"])) != 2:
                    raise ValueError("Both workers must serve the pinned checkpoint")
                if recovery is not None:
                    write_json(recovery, {"attempts": prior["attempts"]+1, "preserved": files})
                try:
                    collect(arm, stage, phase, batch, handles["sockets"], checkpoint)
                except TransportUnavailable:
                    preserve_scored(receipt, path.parent, checkpoint, image, tasks, batch)
                    if recovery is not None:
                        write_json(recovery, {"attempts": prior["attempts"], "preserved": files})
                    raise
                if receipt.exists():
                    preserve_scored(receipt, path.parent, checkpoint, image, tasks, batch)
                if recovery is not None:
                    for name, digest in files.items():
                        if sha256(path.parent / name) != digest:
                            raise ValueError("A previously complete native baseline record changed")
        s = check_summary(path, checkpoint, image, dev, training, batch)
        release = runtime / (path.parent.name + "-release.json")
        bound = {"checkpoint": checkpoint, "summary_sha256": sha256(path)}
        if release.exists():
            if read_json(release) != bound:
                raise ValueError("Completed collection changed since releasing its workers")
        else:
            # Replaying old completed phases must not stop the workers of a
            # later collection which survived a coordinator restart.
            if remote("release_workers").get("status") != "released":
                raise RuntimeError("Could not verify inference worker release")
            write_json(release, bound)
        return path, s

    # The first step exclusively adopts the existing baseline. An incomplete
    # T0 collector never races an independently spawned replacement.
    for arm in ARMS:
        progress("checking initialization", arm, "initial")
        while True:
            tick()
            info = remote("initial", arm)
            if info.get("status") == "ready":
                break
            if info.get("status") != "running":
                raise ValueError(f"Unrecognized supervised checkpoint status for {arm}")
            time.sleep(10)
        known[arm, "initial"] = identity(info)
        path, _ = serve(arm, "initial", "pre")
        evaluation, metrics = load_summary(path)
        mixed = [0 < evaluation["successes_per_task"][task] < 4 for task in dev]
        informative = sum(any(mixed[i:i+2]) for i in range(0, len(mixed), 2))
        metrics["projected_informative_batches_at_4M"] = metrics["projected_two_group_batches_at_4M"] * informative / 20
        before.append((evaluation, metrics))
    report = {"pre": compare(before), "all_initializations_pass": all(x[1]["passes_initial_gate"] for x in before)}
    write_json(runtime / "gate.json", report)
    if not report["all_initializations_pass"]:
        report["outcome"] = "stopped_at_predeclared_gate"
        write_json(root / "pilot-results.json", report)
        progress(report["outcome"])
        return report

    for number in range(1, 5):
        previous = "initial" if number == 1 else f"rl-{number-1}"
        stage = f"rl-{number}"
        for arm in ARMS:
            path, scores = serve(arm, previous, "train", number - 1)
            tape = path.parent / "groups.jsonl"
            parent = known[(arm, previous)]
            spec = {"arm": arm, "batch": number, "parent": parent, "tape_sha256": sha256(tape)}
            receipt = runtime / f"{arm}-{stage}.json"
            tick()
            if receipt.exists():
                record = read_json(receipt)
                if any(record.get(k) != v for k, v in spec.items()):
                    raise ValueError("Optimizer receipt does not match the rollout or parent")
                result = identity(remote("identity", arm, stage))
                if result != record["checkpoint"]:
                    raise ValueError("Remote checkpoint changed since promotion")
            else:
                progress("applying verified rollout batch", arm, stage)
                # The remote adapter owns a durable job keyed by arm and batch, so
                # a lost reply after promotion reattaches to the same update.
                updated = remote("update", arm, str(number), str(tape), parent["policy_id"])
                numeric = updated["state"]
                if (numeric["input_sha256"] != spec["tape_sha256"] or numeric["parent"] != parent or
                        numeric["updated"] != (scores["mixed_groups"] > 0)):
                    raise ValueError("Promoted training state differs from the verified parent or rollout tape")
                result = identity(updated)
                if result != identity(remote("identity", arm, stage)):
                    raise ValueError("Optimizer returned a different promoted checkpoint")
                record = {**spec, "checkpoint": result, "mixed_groups": scores["mixed_groups"],
                          "informative_batch": scores["mixed_groups"] > 0,
                          "generated_tokens": scores["generated_tokens"],
                          "optimizer_steps": numeric["optimizer_steps"], "updated": numeric["updated"],
                          "training_elapsed_seconds": numeric.get("elapsed_seconds")}
                write_json(receipt, record)
            if result["tokenizer_id"] != parent["tokenizer_id"]:
                raise ValueError("Tokenizer changed during optimization")
            known[arm, stage] = result
            updates.append(record)
    for arm in ARMS:
        path, _ = serve(arm, "rl-4", "post")
        after.append(load_summary(path))
    report.update(post=compare(after), batches=updates, outcome="completed")
    write_json(root / "pilot-results.json", report)
    progress(report["outcome"])
    return report


class LocalRun:
    def __init__(self, config):
        if config.stat().st_uid != os.getuid() or config.stat().st_mode & 0o077:
            raise ValueError("Expected a private, user-owned coordinator configuration")
        params = read_json(config)
        def resolve(name):
            return (config.parent / params[name]).resolve()
        self.root = resolve("run_root")
        self.dev_file = resolve("development_tasks")
        self.remote_config = resolve("remote_config")
        self.pid = params["existing_t0_pid"]
        self.image = params["cpu_image"]
        if type(self.pid) is not int or self.pid <= 1 or not re.fullmatch(r"sha256:[0-9a-f]{64}", self.image):
            raise ValueError("Specify the adopted collector PID and content-addressed CPU verifier image")
        self.rl_file = self.root / "data/rl.jsonl"
        for path, expected in [(self.dev_file, DEV_SHA256), (self.rl_file, RL_SHA256),
                               (self.root / "data/sft.jsonl", SFT_SHA256),
                               (self.root / "encoded/sft.jsonl", ENCODED_SHA256)]:
            if sha256(path) != expected:
                raise ValueError(f"Input {path.name} is outside the fixed pilot")
        self.dev = self._tasks(self.dev_file, 40)
        self.training = self._tasks(self.rl_file, 8)
        existing = read_json(self.root / "T0-pre/collection.json")
        if (existing["mode"] != "development" or existing["tasks_sha256"] != DEV_SHA256 or
                existing["image"] != self.image or existing["paired_seed"] != 17 or existing["batch"] != 0):
            raise ValueError("Existing baseline belongs to another pilot")
        self.base = identity(existing)
        contract = read_json(self.root / "record/research_contract.json")
        plan = read_json(self.root / "record/evaluation_plan.json")
        if (plan["status"] != "frozen" or plan["seeds"] != [17] or
                plan["split_hashes"] != {"development": DEV_SHA256, "rl": RL_SHA256, "sft": SFT_SHA256} or
                contract["budgets"]["wall_clock_hours"] != 48 or contract["budgets"]["max_parallel_gpus"] != 4):
            raise ValueError("Run contract differs from the fixed pilot")
        start = datetime.fromisoformat(contract["created_at_utc"]).timestamp()
        self.deadline = start + 48 * 3600
        self.adoption_finished = False

    @staticmethod
    def _tasks(path, n):
        with path.open() as f:
            ids = [json.loads(line)["task_id"] for line in f]
        if len(ids) != n or len(set(ids)) != n:
            raise ValueError("Invalid task inventory")
        return ids

    def tick(self):
        left = self.deadline - time.time()
        if left <= 0:
            raise TimeoutError("The 48-hour pilot budget has elapsed")
        return left

    def remote(self, verb, *args):
        cmd = [sys.executable, str(CODE / "pilot_remote.py"), "--config", str(self.remote_config), verb, *args]
        budget = 50 if verb == "cleanup_connected" else self.tick()
        if verb == "park_workers":
            budget = min(50, budget)
        result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=budget)
        if result.returncode == 75:
            raise TransportUnavailable("Managed route or forwarded socket disconnected")
        if result.returncode == 77:
            raise UserAuthenticationRequired("Restore the authenticated managed route")
        result.check_returncode()
        reply = json.loads(result.stdout)
        if verb == "initial" and args == ("T0",) and reply["status"] == "ready" and identity(reply) != self.base:
            raise ValueError("Remote T0 checkpoint differs from the existing baseline")
        if verb in ("route", "existing_route") and identity(reply) != self.base:
            raise ValueError("Recovered route returned a different base checkpoint")
        if verb == "release_workers":
            self.adoption_finished = True
        return reply

    def wait_t0(self):
        summary = self.root / "T0-pre/summary.json"
        while not summary.exists():
            try:
                os.kill(self.pid, 0)
            except ProcessLookupError:
                # kill(pid, 0) does not signal the collector. Only confirmed
                # disappearance opens the existing directory to a scored-only retry.
                self.adoption_finished = True
                return summary.exists()
            time.sleep(min(10, self.tick()))
        return True

    def collect(self, arm, stage, phase, batch, sockets, checkpoint):
        directory = self.root / collection_name(arm, phase, batch)
        directory.mkdir(mode=0o700, exist_ok=True)
        mode = "development" if batch is None else "train"
        cmd = [sys.executable, "-u", str(CODE / "pilot_collect.py"), "--mode", mode,
               "--tasks", str(self.dev_file if batch is None else self.rl_file),
               "--tasks-sha256", DEV_SHA256 if batch is None else RL_SHA256, "--batch", str(batch or 0),
               "--paired-seed", "17", "--parallel-per-worker", "6", "--policy-id", checkpoint["policy_id"],
               "--tokenizer-id", checkpoint["tokenizer_id"], "--root", str(directory),
               "--image", self.image, "--workers", *sockets]
        summary = directory / "summary.json"
        # The same advisory lock is held by the foreground driver *and* its
        # collector child until both descriptors close. An orphan may finish.
        with (directory / "collector.lock").open("a") as lock:
            waited = False
            while True:
                self.tick()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    waited = True
                    time.sleep(min(5, self.tick()))
            if summary.exists():
                return
            if (arm, phase) != ("T0","pre"):
                check_legacy_failure(directory)
            if waited:
                ready = self.remote("workers", arm, stage)
                if identity(ready) != checkpoint or ready["sockets"] != sockets:
                    raise ValueError("The workers changed while waiting for the adopted collector")
            with (directory / "collector.log").open("ab", buffering=0) as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=(lock.fileno(),))
                try:
                    while True:
                        try:
                            code = proc.wait(timeout=min(self.tick(), 60))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                except BaseException:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait(timeout=10)
                    raise
                if code == 75:
                    raise TransportUnavailable("Collector lost its paired inference transport")
                if code or not summary.exists():
                    raise RuntimeError(f"Collection {arm}/{phase} exited {code}; see {directory}/collector.log")


def run_resilient(operation, now=time.time, sleep=time.sleep):
    runtime = operation.root / "runtime/sequence"
    status = runtime / "transport.json"
    state = read_json(status) if status.exists() else {}
    waiting = ("waiting_for_transport", "authentication_required")
    while True:
        if now() >= operation.deadline:
            write_json(status, {**state, "status":"deadline_elapsed", "deadline_epoch":operation.deadline})
            raise TimeoutError("The 48-hour pilot budget has elapsed")
        try:
            if state.get("status") in waiting:
                delay = min(state["next_probe_epoch"], operation.deadline) - now()
                if delay > 0:
                    sleep(min(delay, 60))
                    continue
                # After an explicit authentication failure, only inspect a
                # master already restored by the user. This cannot prompt.
                verb = "existing_route" if state["status"] == "authentication_required" else "route"
                if operation.remote(verb).get("status") != "ready":
                    raise ValueError("Unexpected recovery probe result")
                state = {**state, "status":"restored", "restored_epoch":now()}
                write_json(status, state)
            return run_sequence(operation.root, operation.image, operation.dev, operation.training,
                                operation.remote, operation.collect, operation.wait_t0, operation.tick)
        except (TransportUnavailable, UserAuthenticationRequired) as error:
            auth = isinstance(error, UserAuthenticationRequired) or state.get("status") == "authentication_required"
            if state.get("status") not in waiting:
                # With no authenticated route, the already-running remote
                # workers remain subject to their original bounded lease.
                parked = "original_baseline_active"
                if operation.adoption_finished or (runtime / "T0-pre-release.json").exists():
                    try:
                        reply = operation.remote("park_workers")
                        if reply.get("status") != "released":
                            raise ValueError("Failed to verify parked inference workers")
                        parked = "released"
                    except (TransportUnavailable, UserAuthenticationRequired):
                        parked = "unconfirmed_remote_lease"
                state = {"attempts":0, "first_failure_epoch":now(), "workers":parked}
            attempts = state["attempts"] + 1
            delay = (60, 120, 240, 300)[min(attempts-1, 3)]
            state.update(status="authentication_required" if auth else "waiting_for_transport",
                         attempts=attempts, next_probe_epoch=min(now()+delay, operation.deadline),
                         deadline_epoch=operation.deadline)
            write_json(status, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--plan", action="store_true", help="Validate frozen inputs; perform no remote or collection work")
    args = p.parse_args()
    operation = LocalRun(args.config.resolve())
    if args.plan:
        print(json.dumps({"validated": True, "arms": ARMS, "adopted_pre_evaluation": "T0",
                          "pre_episodes_per_arm": 160, "training_batches_per_arm": 4,
                          "attempts_per_training_batch": 8, "post_episodes_per_qualifying_arm": 160,
                          "deadline_utc": datetime.fromtimestamp(operation.deadline, timezone.utc).isoformat()}))
        return
    if not (CODE / "pilot_remote.py").is_file() or not operation.remote_config.is_file():
        p.error("The fixed remote adapter and its private configuration are required")
    runtime = operation.root / "runtime"
    runtime.mkdir(mode=0o700, exist_ok=True)
    with (runtime / "sequence.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("Another coordinator already owns this pilot")
        def stop(_number, _frame):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, stop)
        try:
            result = run_resilient(operation)
            print(json.dumps({"outcome": result["outcome"], "report": "pilot-results.json"}), flush=True)
        finally:
            # Before adoption, only the original owner may interrupt the still-
            # running baseline. Its container and time bound remain in force.
            if operation.adoption_finished or (runtime / "sequence/T0-pre-release.json").exists():
                interrupted = sys.exc_info()[0] is not None
                try:
                    if operation.remote("cleanup_connected").get("status") != "released":
                        raise RuntimeError("Remote cleanup did not confirm release")
                    write_json(runtime / "sequence/cleanup.json", {"status":"released"})
                except Exception:
                    write_json(runtime / "sequence/cleanup.json", {"status":"unconfirmed"})
                    if not interrupted:
                        raise


if __name__ == "__main__":
    main()
