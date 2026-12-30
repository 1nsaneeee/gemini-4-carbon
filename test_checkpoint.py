import json
import unittest
from pathlib import Path

from fetch_weights import validate_index
from inference import parameter_count


class CheckpointTests(unittest.TestCase):
    def test_layout(self):
        config = json.loads(Path(__file__).with_name("config.json").read_text())
        self.assertEqual(parameter_count(config), 6_000_000_000_000)
        untied = dict(config, tie_word_embeddings=False)
        self.assertEqual(parameter_count(untied) - parameter_count(config), 220658 * 8192)
        for invalid in (dict(num_key_value_heads=3), dict(num_experts_per_tok=257)):
            with self.assertRaises(ValueError):
                parameter_count(dict(config, **invalid))

    def test_manifest(self):
        files = {str(i): f"model-{i:05}-of-02400.safetensors" for i in range(1, 2401)}
        index = {"weight_map": files, "metadata": {"total_size": 12_000_000_000_000}}
        validate_index(index)
        for bad in (None, [], dict(index, metadata=None), dict(index, weight_map=[])):
            with self.assertRaises(ValueError):
                validate_index(bad)
        with self.assertRaises(ValueError):
            validate_index(dict(index, metadata={"total_size": 1}))
        files["1"] = files["2"]
        with self.assertRaises(ValueError):
            validate_index(index)
        files["1"] = "../model-00001-of-02400.safetensors"
        with self.assertRaises(ValueError):
            validate_index(index)
