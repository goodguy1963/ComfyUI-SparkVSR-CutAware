from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = PACKAGE_ROOT.parents[1]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))


def load_plugin():
    name = "sparkvsr_cutaware_test_plugin"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name,
        PACKAGE_ROOT / "__init__.py",
        submodule_search_locations=[str(PACKAGE_ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PLUGIN = load_plugin()
NODES = sys.modules[f"{PLUGIN.__name__}.nodes"]
PLANNING = sys.modules[f"{PLUGIN.__name__}.core.planning"]


def make_plan(frames: torch.Tensor):
    return PLANNING.build_cut_plan(
        frames=frames,
        fps=10.0,
        fps_source="test",
        cut_frames=[10],
        adaptive_threshold=3.0,
        min_scene_seconds=0.6,
        window_width=2,
        min_content_value=15.0,
        reference_offset_seconds=0.5,
        chunk_len=49,
        overlap_t=8,
    )


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frames = torch.rand((20, 8, 8, 3), generator=torch.Generator().manual_seed(1))
        self.plan = make_plan(self.frames)
        indices = PLANNING.reference_global_indices(self.plan)
        self.references = self.frames[indices]

    @staticmethod
    def fake_run(**kwargs):
        return kwargs["video"].mul(0.5).add(0.5)

    def call_runner(self):
        runner = NODES.SparkVSRCutAwareRunner()
        return runner.run(
            frames=self.frames,
            enhanced_reference_frames=self.references,
            cut_plan=self.plan,
            model_path="fake/model",
            dtype="float32",
            device="cpu",
            cpu_offload=False,
            vae_slicing=False,
            vae_tiling=False,
            upscale=2,
            target_width=0,
            target_height=0,
            upscale_mode="bilinear",
            ref_guidance_scale=1.0,
            tile_size_h=0,
            tile_size_w=0,
            overlap_h=32,
            overlap_w=32,
            seed=42,
            sr_noise_step=399,
            noise_step=0,
            prompt="",
            output_fps=0.0,
            lora_path="",
        )

    def test_runner_calls_spark_once_per_shot_and_preserves_count(self) -> None:
        with mock.patch.object(
            NODES,
            "load_sparkvsr_pipeline",
            return_value=(object(), None, {"cache_hit": False}),
        ), mock.patch.object(NODES, "run_sparkvsr", side_effect=self.fake_run) as run_mock:
            output, fps, report = self.call_runner()

        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(tuple(output.shape), (20, 16, 16, 3))
        self.assertEqual(fps, 10.0)
        self.assertIn('"shot_count": 2', report)
        for call, shot in zip(run_mock.call_args_list, self.plan["shots"]):
            local_refs = [ref["local_index"] for ref in shot["references"]]
            self.assertEqual(call.kwargs["ref_indices"], local_refs)

    def test_wrong_reference_count_is_rejected_before_model_load(self) -> None:
        self.references = self.references[:1]
        with mock.patch.object(NODES, "load_sparkvsr_pipeline") as loader:
            with self.assertRaisesRegex(ValueError, "Expected"):
                self.call_runner()
        loader.assert_not_called()

    def test_long_shot_uses_multiple_windows_but_one_model_call(self) -> None:
        self.frames = torch.rand((100, 8, 8, 3), generator=torch.Generator().manual_seed(2))
        self.plan = PLANNING.build_cut_plan(
            self.frames, 10.0, "test", [], 3.0, 0.6, 2, 15.0, 0.5, 49, 8
        )
        self.references = self.frames[PLANNING.reference_global_indices(self.plan)]
        self.assertGreater(len(self.plan["shots"][0]["windows"]), 1)

        with mock.patch.object(
            NODES,
            "load_sparkvsr_pipeline",
            return_value=(object(), None, {"cache_hit": False}),
        ), mock.patch.object(NODES, "run_sparkvsr", side_effect=self.fake_run) as run_mock:
            output, _fps, _report = self.call_runner()

        run_mock.assert_called_once()
        self.assertEqual(output.shape[0], 100)

    def test_partial_target_size_is_rejected(self) -> None:
        runner = NODES.SparkVSRCutAwareRunner()
        with self.assertRaisesRegex(ValueError, "target_width"):
            runner._validate_run_settings(1920, 0, 0, 0, 32, 32, 0.0)


if __name__ == "__main__":
    unittest.main()
