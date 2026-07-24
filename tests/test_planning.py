from __future__ import annotations

import unittest
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from core.planning import (
    build_cut_plan,
    detect_cut_frames,
    make_temporal_chunks,
    padded_frame_count,
    reference_global_indices,
    resolve_fps,
    validate_cut_plan,
)
from core.preprocess import make_spatial_tiles


def make_frames(count: int, height: int = 8, width: int = 8) -> torch.Tensor:
    values = torch.arange(count, dtype=torch.float32).view(count, 1, 1, 1) / max(1, count)
    return values.expand(count, height, width, 3).clone()


def make_plan(frames: torch.Tensor, cuts: list[int], fps: float = 24.0, chunk_len: int = 49):
    return build_cut_plan(
        frames=frames,
        fps=fps,
        fps_source="test",
        cut_frames=cuts,
        adaptive_threshold=3.0,
        min_scene_seconds=0.6,
        window_width=2,
        min_content_value=15.0,
        reference_offset_seconds=0.5,
        chunk_len=chunk_len,
        overlap_t=8,
    )


class PlanningTests(unittest.TestCase):
    def test_padding_is_at_least_nine_and_8n_plus_one(self) -> None:
        self.assertEqual(padded_frame_count(1), 9)
        self.assertEqual(padded_frame_count(8), 9)
        self.assertEqual(padded_frame_count(9), 9)
        self.assertEqual(padded_frame_count(10), 17)

    def test_temporal_chunks_cover_the_complete_range(self) -> None:
        chunks = make_temporal_chunks(105, 49, 8)
        self.assertEqual(chunks[0], (0, 49))
        self.assertEqual(chunks[-1], (56, 105))
        covered = set()
        for start, end in chunks:
            self.assertEqual(end - start, 49)
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(105)))

    def test_spatial_tiles_keep_upstream_edge_windows(self) -> None:
        tiles = make_spatial_tiles(100, 100, (64, 64), (32, 32))
        self.assertEqual(
            tiles,
            [(0, 64, 0, 64), (0, 64, 32, 100), (32, 100, 0, 64), (32, 100, 32, 100)],
        )
        self.assertEqual(make_spatial_tiles(32, 48, (64, 64), (32, 32)), [(0, 32, 0, 48)])

    def test_no_cut_creates_one_shot_and_stable_reference(self) -> None:
        frames = make_frames(49)
        plan = make_plan(frames, [])
        self.assertEqual(len(plan["shots"]), 1)
        self.assertEqual(reference_global_indices(plan), [12])

    def test_multiple_cuts_create_contiguous_shots(self) -> None:
        frames = make_frames(40)
        plan = make_plan(frames, [10, 25])
        ranges = [(shot["start_frame"], shot["end_frame"]) for shot in plan["shots"]]
        self.assertEqual(ranges, [(0, 10), (10, 25), (25, 40)])
        validate_cut_plan(plan, frames)

    def test_long_shot_has_reference_in_every_window(self) -> None:
        frames = make_frames(100)
        plan = make_plan(frames, [])
        shot = plan["shots"][0]
        refs = [item["local_index"] for item in shot["references"]]
        self.assertGreater(len(shot["windows"]), 1)
        for window in shot["windows"]:
            self.assertTrue(any(window["start"] <= ref < window["end"] for ref in refs))

    def test_reference_batch_order_matches_global_indices(self) -> None:
        frames = make_frames(40)
        plan = make_plan(frames, [10, 25])
        indices = reference_global_indices(plan)
        self.assertEqual(indices, sorted(indices))
        batch_indices = [
            reference["batch_index"]
            for shot in plan["shots"]
            for reference in shot["references"]
        ]
        self.assertEqual(batch_indices, list(range(len(batch_indices))))

    def test_strong_hard_cut_is_detected(self) -> None:
        frames = torch.cat(
            [torch.zeros((12, 16, 16, 3)), torch.ones((12, 16, 16, 3))], dim=0
        )
        cuts = detect_cut_frames(
            frames,
            fps=24.0,
            adaptive_threshold=3.0,
            min_scene_seconds=0.0,
            window_width=2,
            min_content_value=15.0,
        )
        self.assertIn(12, cuts)
        plan = make_plan(frames, cuts)
        self.assertEqual(
            [(shot["start_frame"], shot["end_frame"]) for shot in plan["shots"]],
            [(0, 12), (12, 24)],
        )

    def test_plan_shape_mismatch_is_rejected(self) -> None:
        frames = make_frames(20)
        plan = make_plan(frames, [10])
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_cut_plan(plan, make_frames(21))

    def test_non_finite_fps_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            resolve_fps(float("inf"), None)
        with self.assertRaisesRegex(ValueError, "No valid FPS"):
            resolve_fps(0.0, None)


if __name__ == "__main__":
    unittest.main()
