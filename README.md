# Gemini-4-Carbon

[Quick Start](#quick-start) · [Checkpoint format](#checkpoint-format) · [Configuration](#configuration) · [Loading the weights](#loading-the-weights)

## Quick Start

### Download weights

```bash
git clone https://github.com/1nsaneeee/gemini-4-carbon.git
cd gemini-4-carbon
python fetch_weights.py
```

The checkpoint shards are excluded from the Git checkout due to [GitHub’s file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). [`fetch_weights.py`](./fetch_weights.py) requires Python 3.8+.

## Checkpoint format

| Model | Revision | Format | Total size | Shards | Mean payload per shard |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Gemini-4-Carbon | `main` | Safetensors | 12 TB | 2,400 | 5 GB |

For a sharded checkpoint, keep the index and all shards from the same revision in a single directory. The index maps each parameter name to the shard that contains it. Multiple parameters can share a shard.

Directory layout (abbreviated):

```text
Gemini-4-Carbon/
├── model.safetensors.index.json
├── model-00001-of-02400.safetensors
├── model-00002-of-02400.safetensors
├── ...
└── model-02400-of-02400.safetensors
```

## Configuration

The [reference configuration](./config.json) uses a Mixtral-style decoder with 128 layers, 64 query heads and 8 key/value heads. Each layer routes a token to 8 of 256 experts. Input and output embeddings share weights.

The 6 trillion parameters occupy 12 TB in BF16, excluding Safetensors headers.

```json
{
  "model_id": "Gemini-4-Carbon",
  "revision": "main",
  "weights": "model.safetensors.index.json",
  "architectures": ["MixtralForCausalLM"],
  "model_type": "mixtral",
  "dtype": "bfloat16",
  "vocab_size": 220658,
  "hidden_size": 8192,
  "intermediate_size": 7424,
  "num_hidden_layers": 128,
  "num_attention_heads": 64,
  "num_key_value_heads": 8,
  "num_local_experts": 256,
  "num_experts_per_tok": 8,
  "hidden_act": "silu",
  "max_position_embeddings": 32768,
  "rms_norm_eps": 0.00001,
  "rope_theta": 1000000.0,
  "tie_word_embeddings": true,
  "sliding_window": null,
  "use_cache": true
}
```

### Local inference check

Run `python inference.py` to verify the parameter count without allocating tensors. For a CPU generation test with a tiny, randomly initialized model, run the following in a Python 3.12 environment.

```bash
python -m pip install torch==2.8.0 transformers==4.56.2
python inference.py --smoke-test
```

## Loading the weights

To inspect an individual tensor without loading the entire checkpoint into memory, look up its shard in `weight_map` and open that file with [Safetensors](https://huggingface.co/docs/safetensors/en/index).

```bash
python -m pip install safetensors torch==2.8.0
```

```python
import json
from pathlib import Path

from safetensors import safe_open

root = Path("Gemini-4-Carbon")
index = json.loads((root / "model.safetensors.index.json").read_text())
weight_map = index["weight_map"]

name = next(iter(weight_map))
with safe_open(root / weight_map[name], framework="pt", device="cpu") as shard:
    tensor = shard.get_tensor(name)
    print(name, tensor.shape, tensor.dtype)
```

For larger checkpoints, group parameter names by shard and process one file at a time. See the [Transformers guide to sharded checkpoints](https://huggingface.co/docs/transformers/en/big_models#sharded-checkpoints) for details.
