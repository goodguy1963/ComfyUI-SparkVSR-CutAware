from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from core import model_loader


class FakePipeline:
    load_count = 0

    def __init__(self):
        self.scheduler = types.SimpleNamespace(config={})
        self.vae = types.SimpleNamespace(
            enable_slicing=mock.Mock(),
            enable_tiling=mock.Mock(),
        )
        self.to = mock.Mock(return_value=self)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_count += 1
        return cls()

    def load_lora_weights(self, *args, **kwargs):
        return None

    def fuse_lora(self, *args, **kwargs):
        return None

    def enable_sequential_cpu_offload(self, *args, **kwargs):
        return None


class FakeScheduler:
    @classmethod
    def from_config(cls, config, **kwargs):
        return types.SimpleNamespace(config=config)


class ModelLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        model_loader.clear_model_cache()
        FakePipeline.load_count = 0

    def test_single_entry_cache_reuses_matching_configuration(self) -> None:
        fake_diffusers = types.SimpleNamespace(
            CogVideoXImageToVideoPipeline=FakePipeline,
            CogVideoXDPMScheduler=FakeScheduler,
        )
        with mock.patch.dict(sys.modules, {"diffusers": fake_diffusers}):
            first = model_loader.load_sparkvsr_pipeline(
                "fake/repo", "", "float32", "cpu", False, False, False
            )
            second = model_loader.load_sparkvsr_pipeline(
                "fake/repo", "", "float32", "cpu", False, False, False
            )
            third = model_loader.load_sparkvsr_pipeline(
                "other/repo", "", "float32", "cpu", False, False, False
            )

        self.assertEqual(FakePipeline.load_count, 2)
        self.assertFalse(first[2]["cache_hit"])
        self.assertTrue(second[2]["cache_hit"])
        self.assertFalse(third[2]["cache_hit"])


if __name__ == "__main__":
    unittest.main()
