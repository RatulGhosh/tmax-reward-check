import json
import io
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

import pilot_train as trainer


class TrainerTests(unittest.TestCase):
    def test_progress_is_one_json_record_per_update(self):
        capture = io.StringIO()
        with redirect_stdout(capture):
            trainer.step_receipt("lora", 2, 8000, "cpu", 0.0)
        row = json.loads(capture.getvalue())
        self.assertEqual((row["method"], row["optimizer_step"], row["assistant_tokens"],
                          row["peak_cuda_allocated_bytes"]), ("lora", 2, 8000, 0))
        self.assertGreater(row["elapsed_seconds"], 0)
    def test_checkpoint_identity_binds_weights_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            for name in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]:
                (path / name).write_bytes(b"first")
            before = trainer.checkpoint_identity(path)
            (path / "model.safetensors").write_bytes(b"later")
            after = trainer.checkpoint_identity(path)
            self.assertNotEqual(before["policy_id"], after["policy_id"])
            self.assertEqual(before["tokenizer_id"], after["tokenizer_id"])
            (path / "model.safetensors").unlink()
            self.assertEqual(trainer.tokenizer_identity(path), before["tokenizer_id"])
            (path / "model.safetensors").write_bytes(b"later")
            (path / "tokenizer.json").write_bytes(b"new tokenizer")
            self.assertNotEqual(after["tokenizer_id"], trainer.checkpoint_identity(path)["tokenizer_id"])

    def test_action_logprobs_only_train_right_shifted_response(self):
        states = torch.randn(7, 6, requires_grad=True)
        head = nn.Linear(6, 11, bias=False)
        ids = torch.tensor([1, 2, 3, 4, 5, 6, 7])
        actual = trainer.action_logprobs(states, head, ids, 4, chunk_size=2)
        reference = head(states).log_softmax(-1)[[3, 4, 5], [5, 6, 7]]
        torch.testing.assert_close(actual, reference)
        actual.sum().backward()
        self.assertTrue(torch.all(states.grad[:3] == 0))
        self.assertTrue(torch.all(states.grad[6] == 0))

    def test_group_advantage_preserves_complete_group_and_partial_credit_is_invalid(self):
        self.assertEqual(trainer.group_advantages([1, 1, 1, 1]), [0, 0, 0, 0])
        self.assertEqual(trainer.group_advantages([0, 1, 0, 1]), [-1, 1, -1, 1])
        with self.assertRaises(ValueError):
            trainer.group_advantages([1, 0.5, 0, 1])

    def test_lora_merge_preserves_projection_with_nonzero_update(self):
        torch.manual_seed(2)
        proj = nn.Linear(5, 7, bias=False)
        inp = torch.randn(3, 5)
        adapter = trainer.LoRA(proj, 2)
        torch.testing.assert_close(adapter(inp), proj(inp))
        with torch.no_grad():
            adapter.b.weight.normal_()
        expected = adapter(inp).detach()
        torch.testing.assert_close(adapter.merge()(inp), expected)

    def test_master_adam_resumes_exactly_and_preserves_small_updates(self):
        p = nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
        m = trainer.MasterAdam({"w": p}, lr=1e-5)
        p.grad = torch.ones_like(p)
        m.step()
        with tempfile.TemporaryDirectory() as root:
            m.save(Path(root))
            q = nn.Parameter(p.detach().clone())
            n = trainer.MasterAdam({"w": q}, lr=1e-5)
            n.restore(Path(root), 1)
            for value, opt in ((p, m), (q, n)):
                value.grad = torch.ones_like(value)
                opt.step()
            torch.testing.assert_close(m.state["w"][0], n.state["w"][0], atol=0, rtol=0)
            self.assertLess(n.state["w"][0].item(), 0.99999)
            self.assertEqual(n.step_number, 2)

    def test_policy_gradient_aggregates_only_complete_on_policy_attempts(self):
        group = {"group_id": "g", "policy_id": "p", "tokenizer_id": "t",
                 "attempts": [{"attempt_id": str(i), "reward": int(i < 2),
                               "turns": [{"prompt_ids": [1], "response_ids": [2, 3]}]}
                              for i in range(4)]}
        args = ([group], {"policy_id": "p", "tokenizer_id": "t"}, 4, 5, 20, [])
        rows, summary = trainer.prepare_groups(*args)
        self.assertEqual([adv for _, adv in rows], [1, 1, -1, -1])
        self.assertEqual(summary["tokens"], 8)
        group["attempts"].pop()
        with self.assertRaises(ValueError):
            trainer.prepare_groups(*args)
        group["policy_id"] = "stale"
        with self.assertRaises(ValueError):
            trainer.prepare_groups(*args)

    def test_tiny_qwen_three_arms_and_two_persisted_grpo_updates(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "base"
            cfg = Qwen3Config(vocab_size=24, hidden_size=16, intermediate_size=24,
                              num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, attention_dropout=0.0, max_position_embeddings=32)
            original = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
            original.save_pretrained(base)
            for name in ["tokenizer.json", "tokenizer_config.json"]:
                (base / name).write_text("{}")
            identity = trainer.checkpoint_identity(base)
            examples = Path(temp) / "sft.jsonl"
            turn = {"prompt_ids": [1, 2, 3], "response_ids": [4, 5]}
            examples.write_text(json.dumps({"trajectory_id": "x", "tokenizer_id": identity["tokenizer_id"],
                                            "turns": [turn]}) + "\n")
            for arm in ("direct", "dense", "lora"):
                current = base
                if arm != "direct":
                    current = Path(temp) / arm
                    trainer.main(["sft", "--model", str(base), "--examples", str(examples),
                                  "--method", arm, "--lr", "0.01", "--output", str(current),
                                  "--seed", "17", "--device", "cpu"])
                    self.assertFalse((current / "pilot_optimizer").exists())
                    reloaded = Qwen3ForCausalLM.from_pretrained(current)
                    torch.testing.assert_close(reloaded.model.embed_tokens.weight,
                                               original.model.embed_tokens.weight.float())
                for idx in range(2):
                    tape = Path(temp) / f"tape-{arm}-{idx}"
                    group = {"group_id": f"task{idx}", **trainer.checkpoint_identity(current),
                             "attempts": [{"attempt_id": str(i), "reward": i % 2,
                                           "turns": [{"prompt_ids": [1, 2], "response_ids": [i+4]}]}
                                          for i in range(4)]}
                    tape.write_text(json.dumps(group) + "\n")
                    dest = Path(temp) / f"result-{arm}-{idx}"
                    trainer.main(["grpo", "--model", str(current), "--groups", str(tape),
                                  "--output", str(dest), "--lr", "0.001", "--seed", "17", "--device", "cpu"])
                    info = json.loads((dest / "pilot_state.json").read_text())
                    self.assertEqual(info["optimizer_steps"], idx + 1)
                    self.assertEqual(info["consumed_groups"], [f"task{n}" for n in range(idx + 1)])
                    current = dest


if __name__ == "__main__":
    unittest.main()
