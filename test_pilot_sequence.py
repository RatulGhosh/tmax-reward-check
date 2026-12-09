import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pilot_sequence as seq


class Environment:
    def __init__(self, root, rejected=False):
        self.root, self.rejected, self.events = root, rejected, []
        self.identities = {}
        self.jobs = {}
        self.disconnect = None
        self.dev = [f"dev{i}" for i in range(40)]
        self.train = [f"train{i}" for i in range(8)]
        self.image = "sha256:" + "a" * 64
        self.tok = "b" * 64
        for arm in ("T0", "T1", "T2"):
            self.identities[(arm, "initial")] = self.identity(arm)
        self.summarize("T0", "initial", "pre", None)

    def identity(self, key):
        return {"policy_id": hashlib.sha256(key.encode()).hexdigest(), "tokenizer_id": self.tok}

    def remote(self, verb, *args):
        self.events.append((verb, *args))
        if verb in ("release_workers", "cleanup"):
            return {"status": "released"}
        if verb == "initial":
            return {"status": "ready", **self.identities[(args[0], "initial")]}
        if verb in ("identity", "workers"):
            return {**self.identities[tuple(args)], **({"sockets": ["a", "b"]} if verb == "workers" else {})}
        arm, idx, tape, parent = args
        key = (arm, int(idx))
        if key in self.jobs:
            self.events.append(("reattach", *key))
            return self.jobs[key]
        self.assert_update(arm, int(idx), parent)
        result = self.identity(f"{arm}/{idx}")
        self.identities[(arm, f"rl-{idx}")] = result
        self.jobs[key] = {**result, "state": {"updated": True, "optimizer_steps": int(idx),
            "input_sha256": seq.sha256(Path(tape)), "parent": self.identities[(arm,"initial" if idx == "1" else f"rl-{int(idx)-1}")]}}
        if self.disconnect == key:
            self.disconnect = None
            raise ConnectionError("lost reply after remote promotion")
        return self.jobs[key]

    def assert_update(self, arm, idx, parent):
        assert (arm, f"rl-{idx}") not in self.identities, "duplicate optimizer update"
        assert self.identities[(arm, "initial" if idx == 1 else f"rl-{idx-1}")]["policy_id"] == parent

    def summarize(self, arm, stage, phase, batch):
        path = self.root / seq.collection_name(arm, phase, batch)
        path.mkdir(exist_ok=True)
        tasks = self.dev if batch is None else self.train[2*batch:2*batch+2]
        scores = {key: int(i < 5 and not (arm == "T1" and self.rejected)) for i, key in enumerate(tasks)}
        data = {"mode": "development" if batch is None else "train", "successes_per_task": scores,
                "paired_seed": 17, "image": self.image, "batch": batch or 0,
                "tasks_sha256": seq.DEV_SHA256 if batch is None else seq.RL_SHA256,
                "n_groups": len(tasks), "attempts": len(tasks)*4, "successes": sum(scores.values()),
                "generated_tokens": 9000, "mixed_groups": sum(scores.values()), **self.identities[arm,stage]}
        seq.write_json(path / "summary.json", data)
        if batch is not None:
            tape = [{"group_id": task, **self.identities[arm,stage], "attempts": [
                {"attempt_id": str(i), "reward": int(i < scores[task])} for i in range(4)]} for task in tasks]
            (path / "groups.jsonl").write_text("".join(json.dumps(g)+"\n" for g in tape))
        return data

    def collect(self, arm, stage, phase, batch, sockets, identity):
        self.events.append(("collect", arm, stage, phase))
        assert (arm, phase) != ("T0", "pre"), "existing baseline launched twice"
        self.summarize(arm, stage, phase, batch)

    def run(self):
        return seq.run_sequence(self.root, self.image, self.dev, self.train, self.remote, self.collect,
                                lambda: None, lambda: None)


class SequenceTests(unittest.TestCase):
    def test_common_gate_failure_stops_all_training(self):
        with tempfile.TemporaryDirectory() as root:
            env = Environment(Path(root), rejected=True)
            result = env.run()
            self.assertFalse(result["all_initializations_pass"])
            self.assertFalse(any(e[0] == "update" for e in env.events))
            self.assertEqual({e[1] for e in env.events if e[0] == "collect"}, {"T1", "T2"})

    def test_paired_progress_resumes_without_repeating_an_update(self):
        with tempfile.TemporaryDirectory() as root:
            env = Environment(Path(root))
            report = env.run()
            self.assertTrue(report["all_initializations_pass"])
            self.assertEqual([e[1] for e in env.events if e[0] == "update"], ["T0","T1","T2"]*4)
            env.events.clear()
            self.assertEqual(env.run()["post"], report["post"])
            self.assertFalse(any(e[0] in ("update","collect","workers","release_workers") for e in env.events))

    def test_resume_after_remote_promotion_reattaches_existing_update(self):
        with tempfile.TemporaryDirectory() as root:
            env = Environment(Path(root))
            env.disconnect = ("T0", 2)
            with self.assertRaises(ConnectionError):
                env.run()
            self.assertTrue(env.run()["all_initializations_pass"])
            self.assertEqual(len(env.jobs), 12)
            self.assertIn(("reattach", "T0", 2), env.events)
