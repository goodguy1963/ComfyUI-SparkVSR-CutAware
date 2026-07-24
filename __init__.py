"""Cut-aware SparkVSR custom nodes for ComfyUI."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

try:
    import folder_paths

    _model_dir = os.path.join(folder_paths.models_dir, "sparkvsr")
    os.makedirs(_model_dir, exist_ok=True)
    folder_paths.add_model_folder_path("sparkvsr", _model_dir)
except ImportError:
    logger.debug("folder_paths is unavailable; SparkVSR model folder was not registered.")
except Exception as exc:  # ComfyUI should still show an actionable node import error.
    logger.warning("Could not register models/sparkvsr: %s", exc)

from .nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    SparkVSRCutAwarePlanner,
    SparkVSRCutAwareRunner,
)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "SparkVSRCutAwarePlanner",
    "SparkVSRCutAwareRunner",
]
