"""Exercise the guarded Qwen3 training path on a randomly initialized tiny model."""

import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pilot_train import MasterAdam, _accumulate


def main():
    torch.manual_seed(17)
    config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, tie_word_embeddings=False, use_cache=False)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    projection = model.model.layers[0].self_attn.o_proj.weight
    optimizer = MasterAdam({"projection": projection}, lr=0.01)
    initial = projection.detach().clone()
    turn = {"prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6]}
    _accumulate(model, turn, None, len(turn["response_ids"]))
    optimizer.step()
    if not torch.isfinite(projection).all() or torch.equal(initial, projection):
        raise RuntimeError("Qwen3 CUDA update failed")
    receipt = {"qwen3_cuda_backward": "passed", "peak_bytes": torch.cuda.max_memory_allocated()}
    Path("/scratch/output/receipt.json").write_text(json.dumps(receipt) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
