"""Inspect the reference MoE layout or run a small local generation test."""

import argparse
import json
from pathlib import Path


def parameter_count(config):
    d = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv = config["num_key_value_heads"]
    experts = config["num_local_experts"]
    if not (heads > 0 and kv > 0 and d % heads == heads % kv == 0):
        raise ValueError("Invalid grouped-query attention dimensions")
    if not 0 < config["num_experts_per_tok"] <= experts:
        raise ValueError("Invalid router top-k")
    attention = 2 * d * (d + kv * (d // heads))
    router = d * experts
    mlp = experts * 3 * d * config["intermediate_size"]
    embeddings = d * config["vocab_size"] * (1 if config["tie_word_embeddings"] else 2)
    return embeddings + config["num_hidden_layers"] * (attention + router + mlp + 2 * d) + d


def smoke_test(config):
    import torch
    from transformers import MixtralConfig, MixtralForCausalLM

    tiny = dict(config, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
                num_experts_per_tok=2, vocab_size=128, dtype="float32")
    torch.manual_seed(42)
    model = MixtralForCausalLM(MixtralConfig(**tiny)).eval()
    if model.num_parameters() != parameter_count(tiny):
        raise ValueError("Parameter count differs from the reference implementation")
    with torch.inference_mode():
        tokens = torch.tensor([[1, 42, 17]])
        output = model.generate(tokens, max_new_tokens=8, do_sample=False, pad_token_id=0)
    print("Tiny random model | generated token IDs:", output[0, tokens.size(1):].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="generate with a tiny random model")
    args = parser.parse_args()
    try:
        config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
        count = parameter_count(config)
        if config["dtype"] != "bfloat16" or count * 2 != 12_000_000_000_000:
            raise ValueError("Expected a 12 TB BF16 tensor payload")
        print(f"{config['model_id']} | {count:,} parameters | {count * 2:,} bytes (BF16)")
        if args.smoke_test:
            smoke_test(config)
        else:
            print("Run python fetch_weights.py for checkpoint setup.")
    except ImportError as exc:
        parser.error(f"{exc}. Install torch==2.8.0 and transformers==4.56.2 for --smoke-test.")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))

if __name__ == "__main__":
    main()
