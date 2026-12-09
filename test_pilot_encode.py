"""Run with QWEN_TOKENIZER pointing to the pinned Qwen3-4B tokenizer snapshot."""

import os
import unittest

from pilot_encode import encode_episode
from qwen_worker import BASH
from run_check import SYSTEM


@unittest.skipUnless(os.environ.get("QWEN_TOKENIZER"), "set QWEN_TOKENIZER to the local pinned tokenizer")
class EncodingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(os.environ["QWEN_TOKENIZER"], local_files_only=True)

    def test_only_assistant_action_and_eos_receive_loss(self):
        user = {"role": "user", "content": "Convert the fixture to a JSON array."}
        action = {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
                  "function": {"name": "bash", "arguments": {"command": "cat input.csv"}}}]}
        observation = {"role": "tool", "content": "name\nAda"}
        finish = {"role": "assistant", "content": "Finished."}
        row = {"trajectory_id": "fixture", "messages": [user, action, observation, finish]}
        turns, omitted = encode_episode(row, self.tokenizer, BASH, 16384)
        self.assertEqual(omitted, 0)
        self.assertEqual(len(turns), 2)
        for i, end in enumerate((2, 4)):
            history = [{"role": "system", "content": SYSTEM}] + row["messages"][:end]
            prompt = self.tokenizer.apply_chat_template(history[:-1], tools=[BASH], tokenize=True,
                                                        add_generation_prompt=True, enable_thinking=False)
            self.assertEqual(turns[i]["prompt_ids"], prompt)
            canonical = self.tokenizer.apply_chat_template(history, tools=[BASH], tokenize=False,
                                                            add_generation_prompt=False, enable_thinking=False)
            decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False,
                                                        clean_up_tokenization_spaces=False)
            target = turns[i]["response_ids"]
            self.assertEqual(canonical, decode(prompt) + decode(target) + "\n")
            self.assertEqual(target.count(self.tokenizer.eos_token_id), 1)
            self.assertEqual(target[-1], self.tokenizer.eos_token_id)
            self.assertNotIn("<think>", decode(target))
            self.assertNotIn(observation["content"], decode(target))

    def test_embedded_assistant_marker_rejects_entire_example(self):
        row = {"trajectory_id": "fixture", "messages": [
            {"role": "user", "content": "Convert a fixture"},
            {"role": "assistant", "content": "a<|im_start|>assistant\nb"}]}
        with self.assertRaises(ValueError):
            encode_episode(row, self.tokenizer, BASH, 16384)


if __name__ == "__main__":
    unittest.main()
