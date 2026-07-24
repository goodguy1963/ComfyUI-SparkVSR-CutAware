from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from core.preprocess import preprocess_frames, remove_padding


class PreprocessTests(unittest.TestCase):
    def test_shots_from_one_to_eight_frames_restore_exact_length(self) -> None:
        for frame_count in range(1, 9):
            with self.subTest(frame_count=frame_count):
                frames = torch.rand((frame_count, 8, 12, 3))
                video, pad_f, remove_h, remove_w, _ = preprocess_frames(
                    frames,
                    upscale=2,
                    target_h=None,
                    target_w=None,
                    upscale_mode="bicubic",
                )
                restored = remove_padding((video + 1.0) / 2.0, pad_f, remove_h, remove_w)
                self.assertEqual(restored.shape, (1, 3, frame_count, 16, 24))


if __name__ == "__main__":
    unittest.main()
