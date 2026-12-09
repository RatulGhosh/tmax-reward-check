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

    def test_adopted_dead_collector_reuses_scores_and_same_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            env = Environment(Path(root), rejected=True)
            folder = env.root / "T0-pre"
            s = seq.read_json(folder / "summary.json")
            (folder / "summary.json").unlink()
            contract = {k:s[k] for k in ("policy_id","tokenizer_id","mode","batch","tasks_sha256","paired_seed","image")}
            seq.write_json(folder / "collection.json", contract)
            key = "001-dev0-1"
            seq.write_json(folder / "results" / (key+".json"), {"job":1,"attempt":1,"task_id":"dev0",
                           "status":"scored","reward":1,"event_file":key+"-orig.jsonl"})
            (folder / "events").mkdir()
            (folder / "events" / (key+"-orig.jsonl")).write_text("{}\n")
            preserved = seq.sha256(folder / "results" / (key+".json"))
            recovered = []
            def collect(arm, stage, phase, batch, sockets, ident):
                if arm != "T0":
                    return env.collect(arm, stage, phase, batch, sockets, ident)
                recovered.append((phase, stage, ident))
                env.summarize(arm, stage, phase, batch)
            result = seq.run_sequence(env.root, env.image, env.dev, env.train, env.remote, collect,
                                      lambda: False, lambda: None)
            self.assertFalse(result["all_initializations_pass"])
            self.assertEqual(recovered, [("pre","initial",env.identities["T0","initial"])])
            self.assertEqual(seq.sha256(folder / "results" / (key+".json")), preserved)


class TransportRecoveryTests(unittest.TestCase):
    def test_wake_restores_same_scored_files_and_reprobes_both_workers(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp:
            env = Environment(Path(temp), rejected=True)
            op = Mock(root=env.root, image=env.image, dev=env.dev, training=env.train,
                      adoption_finished=True, deadline=2000)
            now = [100]
            op.tick.side_effect = lambda: op.deadline - now[0]
            op.wait_t0.return_value = True
            arm = 'T1'
            d = env.root / (arm+'-pre')
            saved = d / 'results/001-dev0-1.json'
            transcript = d / 'events/001-dev0-1-old.jsonl'
            def remote(verb, *args):
                if verb in ('park_workers','route','existing_route'):
                    return {'status':'ready' if verb.endswith('route') else 'released'}
                return env.remote(verb,*args)
            op.remote.side_effect = remote
            def interrupt(arm, stage, phase, batch, sockets, checkpoint):
                seq.write_json(d/'collection.json', dict(checkpoint, mode='development', batch=0, paired_seed=17,
                                                       image=env.image, tasks_sha256=seq.DEV_SHA256))
                seq.write_json(saved, {'job':1,'attempt':1,'task_id':'dev0','status':'scored','reward':1,
                                       'event_file':transcript.name})
                transcript.parent.mkdir()
                transcript.write_text('{}\n')
                raise seq.TransportUnavailable('paired sockets disconnected')
            op.collect.side_effect = interrupt
            def power_loss(seconds):
                now[0] += seconds
                raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                seq.run_resilient(op, now=lambda:now[0], sleep=power_loss)
            preserved = seq.sha256(saved)
            record=seq.read_json(env.root/'runtime/sequence/transport.json')
            self.assertEqual(record['status'],'waiting_for_transport')
            def resume(arm,stage,phase,batch,sockets,checkpoint):
                if arm=='T1':
                    self.assertEqual(seq.sha256(saved),preserved)
                    self.assertEqual(checkpoint,env.identities[arm,stage])
                env.collect(arm,stage,phase,batch,sockets,checkpoint)
            op.collect.side_effect=resume
            report=seq.run_resilient(op, now=lambda:now[0],sleep=lambda s:now.__setitem__(0,now[0]+s))
            self.assertEqual(report['outcome'],'stopped_at_predeclared_gate')
            self.assertEqual(seq.sha256(saved),preserved)
            self.assertEqual([e for e in env.events if e==('workers','T1','initial')],
                             [('workers','T1','initial')]*2)

    def test_authentication_wait_only_checks_existing_route_and_expires(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp:
            op=Mock(root=Path(temp),deadline=220,adoption_finished=True)
            now=[100]
            op.tick.side_effect=lambda:op.deadline-now[0]
            calls=[]
            def remote(verb,*args):
                calls.append(verb)
                if verb=='initial': raise seq.UserAuthenticationRequired('unavailable credentials')
                if verb in ('park_workers','existing_route'): raise seq.TransportUnavailable('no managed master')
                self.fail(verb)
            op.remote.side_effect=remote
            with self.assertRaises(TimeoutError):
                seq.run_resilient(op, now=lambda:now[0],sleep=lambda s:now.__setitem__(0,now[0]+s))
            self.assertEqual(calls.count('initial'),1)
            self.assertNotIn('route',calls)
            self.assertEqual(now[0],220)
            self.assertEqual(seq.read_json(op.root/'runtime/sequence/transport.json')['status'],'deadline_elapsed')

    def test_preserved_transcript_tampering_blocks_workers_after_restart(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp:
            env = Environment(Path(temp), rejected=True)
            d = env.root/'T1-pre'
            checkpoint = env.identities['T1','initial']
            seq.write_json(d/'collection.json', dict(checkpoint, mode='development', batch=0, paired_seed=17,
                                                   image=env.image, tasks_sha256=seq.DEV_SHA256))
            transcript = d/'events/001-dev0-1-orig.jsonl'
            transcript.parent.mkdir()
            transcript.write_text('{}\n')
            seq.write_json(d/'results/001-dev0-1.json', dict(job=1, attempt=1, task_id='dev0', status='scored',
                                                            reward=1, event_file=transcript.name))
            receipt=env.root/'runtime/sequence/T1-pre-preserved.json'
            seq.preserve_scored(receipt,d,checkpoint,env.image,env.dev,None)
            transcript.write_text('{"changed":true}\n')
            remote = Mock(side_effect=env.remote)
            with self.assertRaisesRegex(ValueError,'previously complete native'):
                seq.run_sequence(env.root,env.image,env.dev,env.train,remote,env.collect,lambda:True,lambda:None)
            self.assertFalse(any(e[0]=='workers' for e in env.events))

    def test_legacy_missing_native_verifier_error_stays_fatal(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            (d/'collector.log').write_text('RuntimeError: Missing native scores after retries for jobs: [1]\n')
            def row(frame,exc):
                return dict(status='infrastructure_error',error='  File "run_check.py", line 56, in '+frame+'\n'+exc)
            err=d/'errors/001-a-1-invocation.json'
            seq.write_json(err,row('model_call','ConnectionRefusedError: [Errno 61] Connection refused'))
            seq.check_legacy_failure(d)
            seq.write_json(err,row('grade','ConnectionRefusedError: [Errno 61] Connection refused'))
            with self.assertRaisesRegex(RuntimeError,'non-transport'):
                seq.check_legacy_failure(d)

    def test_network_backoff_reaches_five_minutes_and_stops_at_deadline(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp:
            op = Mock(root=Path(temp), deadline=1010, adoption_finished=True)
            now = [100]
            op.tick.side_effect = lambda: op.deadline - now[0]
            seen = []
            def remote(verb, *args):
                if verb == 'park_workers':
                    return {'status': 'released'}
                seen.append((verb, now[0]))
                raise seq.TransportUnavailable('route unavailable')
            op.remote.side_effect = remote
            def wait(seconds):
                self.assertLessEqual(seconds,60)
                now[0] += seconds
            with self.assertRaises(TimeoutError):
                seq.run_resilient(op, now=lambda:now[0], sleep=wait)
            self.assertEqual(seen, [('initial',100),('route',160),('route',280),('route',520),('route',820)])
            self.assertEqual(now[0],1010)
            self.assertEqual(seq.read_json(op.root/'runtime/sequence/transport.json')['workers'],'released')
