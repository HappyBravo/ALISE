import os
import copy
import json
import time
import logging
import threading
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_SCORING_CONFIG: Dict[str, Any] = {
    "version": "default",
    "feature_weights": {
        "global_vec_sim": 0.35,
        "local_crop_vec_sim": 0.22,
        "person_arcface_sim": 0.45,
        "character_caformer_sim": 0.42,
        "text_vec_sim": 0.30,
        "person_named_match": 0.35,
        "character_named_match": 0.32,
        "category_match": 0.10,
        "tags_match": 0.20,
        "description_match": 0.18,
        "colors_match": 0.10,
        "multi_crop_support": 0.08,
        "dual_modality_hit": 0.16,
        "identity_plus_context": 0.25,
    },
    "pipeline_weights": {
        "person": {
            "arcface_vector_weight": 0.45,
            "named_identity_bonus": 0.35,
            "context_interaction_bonus": 0.25,
        },
        "character": {
            "caformer_vector_weight": 0.42,
            "named_character_bonus": 0.32,
            "context_interaction_bonus": 0.25,
        },
        "universal": {
            "global_vector_weight": 0.35,
            "local_crop_vector_weight": 0.22,
            "category_weight": 0.10,
            "tags_weight": 0.20,
            "description_weight": 0.18,
            "colors_weight": 0.10,
        },
        "cross_modal": {
            "text_vector_weight": 0.30,
            "multi_crop_bonus": 0.08,
            "dual_modality_bonus": 0.16,
        },
    },
    "thresholds": {
        "strong_person_arcface": 0.60,
        "strong_character_caformer": 0.60,
        "min_nature_confidence": 0.40,
        "min_crop_px": 48,
    },
}


class WeightRegistry:
    """
    Loads configs/scoring_weights.json and hot-reloads automatically
    whenever the file's modification time changes on disk.
    """

    def __init__(self, weights_path: Optional[str] = None, check_interval_sec: float = 1.0):
        project_root = Path(__file__).resolve().parents[2]
        default_path = project_root / "configs" / "scoring_weights.json"
        self.weights_path = str(Path(weights_path)) if weights_path else str(default_path)
        self.check_interval_sec = max(0.0, float(check_interval_sec))

        self._lock = threading.Lock()
        self._cached_mtime: Optional[float] = None
        self._last_check_ts: float = 0.0
        self._config: Dict[str, Any] = copy.deepcopy(DEFAULT_SCORING_CONFIG)
        self.reload_if_changed(force=True)

    def reload_if_changed(self, force: bool = False) -> bool:
        if not self.weights_path:
            return False

        now = time.monotonic()
        if not force and (now - self._last_check_ts) < self.check_interval_sec:
            return False

        if not os.path.exists(self.weights_path):
            self._last_check_ts = now
            return False

        try:
            current_mtime = os.path.getmtime(self.weights_path)
        except OSError:
            self._last_check_ts = now
            return False

        if not force and self._cached_mtime == current_mtime:
            self._last_check_ts = now
            return False

        with self._lock:
            if not force and self._cached_mtime == current_mtime:
                self._last_check_ts = now
                return False
            try:
                with open(self.weights_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)

                merged = copy.deepcopy(DEFAULT_SCORING_CONFIG)
                merged["version"] = str(loaded.get("version", "trained"))
                for section in ("feature_weights", "pipeline_weights", "thresholds"):
                    if isinstance(loaded.get(section), dict):
                        for k, v in loaded[section].items():
                            if isinstance(v, dict) and isinstance(merged[section].get(k), dict):
                                merged[section][k].update(v)
                            else:
                                merged[section][k] = v

                self._config = merged
                self._cached_mtime = current_mtime
                self._last_check_ts = now
                logger.info(
                    f"Loaded scoring weights (version={merged['version']}) from {self.weights_path}"
                )
                return True
            except Exception as exc:
                self._last_check_ts = now
                logger.warning(
                    f"Could not reload {self.weights_path} ({exc}); keeping previous weights."
                )
                return False

    def get_config(self) -> Dict[str, Any]:
        self.reload_if_changed()
        return self._config

    def get_feature_weights(self) -> Dict[str, float]:
        return self.get_config()["feature_weights"]

    def get_pipeline_weights(self) -> Dict[str, Dict[str, float]]:
        return self.get_config()["pipeline_weights"]

    def get_thresholds(self) -> Dict[str, float]:
        return self.get_config()["thresholds"]