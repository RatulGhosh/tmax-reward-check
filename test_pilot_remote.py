"""Regression checks for guarded worker lookup and resumable, scoped update slots."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import pilot_host


class RemoteUpdates(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.code = self.root / "code"
        self.code.mkdir()
        self.ids = {"policy_id": "1" * 64, "tokenizer_id": "2" * 64}
        self.cfg = {"root": str(self.root), "base": str(self.root / "base"), "base_identity": self.ids,
                    "trainer_code": str(self.code), "image": "fake", "image_digest": "fake",
                    "training_gpu": 2, "batches": 4, "podman_storage": "/unused", "xdg_runtime": "/unused",
                    "deadline_epoch": time.time() + 3600, "worker_gpus": [6, 7]}
        self.config = self.root / "private.json"
        self.config.write_text(json.dumps(self.cfg))
        # This fixture is intentionally independent of GPU training. One append
        # per supervised invocation makes accidental duplicate updates observable.
        fake = """#!/usr/bin/env bash
set -eu
mkdir -p "$1/artifacts/checkpoint"
printf 'one\\n' >> "$1/invocations"
python3 - "$1" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1])
manifest=json.loads((run.parent/'manifest.json').read_text())
out={'parent':{'policy_id':manifest['parent']},'input_sha256':manifest['sha256'],
     'stage':'grpo','updated':True,'optimizer_steps':1,
     'checkpoint':{'policy_id':'3'*64,'tokenizer_id':'2'*64}}
(run/'artifacts/checkpoint/pilot_state.json').write_text(json.dumps(out))
PY
"""
        (self.code / "pilot_launch.sh").write_text(fake)
        rows = [dict(self.ids, group_id=str(i), attempts=[{} for _ in range(4)]) for i in range(2)]
        self.tape = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        self.request = {"verb": "update", "arm": "T0", "batch": 1, "parent": self.ids["policy_id"],
                        "size": len(self.tape), "sha256": hashlib.sha256(self.tape).hexdigest()}

    def call(self, request, body=b"", check=True):
        ret = subprocess.run([sys.executable, pilot_host.__file__, str(self.config)],
                             input=json.dumps(request).encode() + b"\n" + body, capture_output=True, timeout=8)
        if not check:
            return ret
        self.assertEqual(ret.returncode, 0, ret.stderr.decode())
        return json.loads(ret.stdout)

    def test_repeated_start_is_one_promoted_update(self):
        self.call(self.request, self.tape)
        self.call(self.request, self.tape)
        for _ in range(50):
            result = self.call(dict(self.request, verb="poll"))
            if result["status"] == "ready":
                break
            time.sleep(.1)
        self.assertEqual(result["state"]["input_sha256"], self.request["sha256"])
        self.assertEqual(result["policy_id"], "3" * 64)
        self.assertEqual((self.root / "T0/rl-1/run/invocations").read_text(), "one\n")
        self.assertEqual(self.call(self.request, self.tape), result)
        altered = self.tape + b" "
        changed = dict(self.request, size=len(altered), sha256=hashlib.sha256(altered).hexdigest())
        self.assertNotEqual(self.call(changed, altered, check=False).returncode, 0)

    def test_wrong_parent_and_elapsed_global_deadline_fail_before_job(self):
        self.assertNotEqual(self.call(dict(self.request, parent="f"*64), self.tape, check=False).returncode, 0)
        self.config.write_text(json.dumps(dict(self.cfg, deadline_epoch=time.time() - 1)))
        self.assertNotEqual(self.call(self.request, self.tape, check=False).returncode, 0)
        self.assertFalse((self.root / "T0").exists())

    def test_read_only_lookup_never_releases_a_live_worker(self):
        with mock.patch.object(pilot_host, "owned_workers", return_value=[(6, "a", "other", True)]), \
                mock.patch.object(pilot_host, "release") as release:
            with self.assertRaises(RuntimeError):
                pilot_host.workers(self.cfg, "T0", "initial", read_only=True)
            release.assert_not_called()


class TransportClassification(unittest.TestCase):
    def test_transport_vs_hard_ssh_errors(self):
        import pilot_remote as remote
        for text in ['ssh: Could not resolve hostname bastion: nodename nor servname provided, or not known',
                     'ssh: connect to host host port 22: Operation timed out',
                     'client_loop: send disconnect: Broken pipe']:
            self.assertEqual(remote.ssh_failure_code(255,text),75)
        self.assertEqual(remote.ssh_failure_code(255,'host: Permission denied (publickey).'),77)
        self.assertIsNone(remote.ssh_failure_code(255,'Host key verification failed.'))
        self.assertIsNone(remote.ssh_failure_code(1,'RuntimeError: Checkpoint identity mismatch'))
        self.assertIsNone(remote.ssh_failure_code(1,'Connection refused'))
        self.assertIsNone(remote.ssh_failure_code(255,'WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!\nConnection reset by peer'))

    def test_only_inference_socket_tracebacks_retry(self):
        import pilot_collect
        def row(frame,exc):
            return dict(status='infrastructure_error',error='  File "run_check.py", line 56, in '+frame+'\n'+exc)
        self.assertTrue(pilot_collect.inference_disconnect(row('model_call','ConnectionRefusedError: [Errno 61] Connection refused')))
        self.assertFalse(pilot_collect.inference_disconnect(row('grade','ConnectionRefusedError: [Errno 61] Connection refused')))
        self.assertFalse(pilot_collect.inference_disconnect(row('model_call','ValueError: wrong checkpoint')))
        self.assertFalse(pilot_collect.inference_disconnect(row('model_call','TimeoutError: timed out')))


if __name__ == "__main__":
    unittest.main()
