import os
import time
import logging
from typing import Dict, Any, List, Optional

from .db_helpers import VectorIndex, connect_sqlite_readonly
from .visual_search import score_visual_candidates
from .text_search import score_text_candidates
from .weight_registry import WeightRegistry
from .query_router import run_metadata_only_search, apply_hard_filters_to_matches

logger = logging.getLogger(__name__)


class SearchEngine:
    """
    Zero-write Hybrid Vector + Indexed SQLite Search Engine for ALICE.
    Consumes extracted in-memory features from ALICE_Orchestrator and ranks matching
    images across Image-Only, Text-Only, and Hybrid queries using trained weights.
    """

    def __init__(self,
                 db_path: str,
                 weight_registry: Optional[WeightRegistry] = None,
                 enable_disk_cache: bool = True):
        self.db_path = db_path
        self.weight_registry = weight_registry or WeightRegistry()
        self.vector_index = VectorIndex(db_path=self.db_path, enable_disk_cache=enable_disk_cache)

    def warmup(self) -> None:
        """Pre-loads or builds the compact float16 VectorIndex (ideal during server startup)."""
        if self.db_path and os.path.exists(self.db_path):
            self.vector_index.ensure_fresh()
    
    def search_by_metadata(self,
                           filters: Dict[str, Any],
                           top_k: int = 12,
                           text_query: Optional[str] = None) -> Dict[str, Any]:
        """Instant RAM-only search for filter-only queries (color, orientation, device, resolution)."""
        if not self.db_path or not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Main SQLite database not found: {self.db_path}")
        return run_metadata_only_search(
            vector_index=self.vector_index,
            filters=filters,
            top_k=top_k,
            text_query=text_query,
        )

    def search(self,
               extracted: Dict[str, Any],
               query_image_path: Optional[str] = None,
               text_query: Optional[str] = None,
               min_score: float = 0.45,
               top_k: int = 12,
               require_text_match: bool = False,
               image_weight: Optional[float] = None,
               text_weight: Optional[float] = None,
               raw_visual_sim_floor: float = 0.50,
               raw_text_sim_floor: float = 0.06,
               hard_filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.db_path or not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Main SQLite database not found: {self.db_path}")

        t0 = time.perf_counter()
        self.vector_index.ensure_fresh()

        cfg = self.weight_registry.get_config()
        fw = cfg["feature_weights"]

        if image_weight is None or text_weight is None:
            w_vis = float(fw.get("global_vec_sim", 0.60))
            w_txt = float(fw.get("text_vec_sim", 0.40))
            denom = (w_vis + w_txt) or 1.0
            resolved_img_w = w_vis / denom
            resolved_txt_w = w_txt / denom
        else:
            resolved_img_w = image_weight
            resolved_txt_w = text_weight

        has_image = bool(query_image_path and query_image_path.strip())
        has_text = bool(text_query and text_query.strip())
        search_mode = "hybrid" if (has_image and has_text) else ("image" if has_image else "text")

        candidate_pool_limit = max(top_k * (8 if hard_filters else 4), 80 if hard_filters else 40)

        con = connect_sqlite_readonly(self.db_path)
        try:
            visual_candidates: Dict[int, Dict[str, Any]] = {}
            text_candidates: Dict[int, Dict[str, Any]] = {}

            if has_image:
                visual_candidates = score_visual_candidates(
                    con=con,
                    image_record=extracted["images"][0] if extracted["images"] else {},
                    extracted_objects=extracted["detections"],
                    raw_sim_floor=raw_visual_sim_floor,
                    candidate_limit=candidate_pool_limit,
                    weights_cfg=cfg,
                    vector_index=self.vector_index,
                )

            if has_text:
                text_candidates = score_text_candidates(
                    con=con,
                    text_expansion=extracted["text_expansion"],
                    text_vectors=extracted["text_vectors"],
                    raw_sim_floor=raw_text_sim_floor,
                    candidate_limit=candidate_pool_limit,
                    weights_cfg=cfg,
                    vector_index=self.vector_index,
                )

            if search_mode == "image":
                ranked_matches = [
                    {**entry, "final_score": round(entry["visual_score"], 4), "text_score": 0.0}
                    for entry in visual_candidates.values()
                    if entry["visual_score"] >= min_score or entry.get("bypass_threshold", False)
                ]
                ranked_matches.sort(
                    key=lambda x: x.get("rank_score", x["final_score"]),
                    reverse=True,
                )

            elif search_mode == "text":
                ranked_matches = [
                    {**entry, "final_score": round(entry["text_score"], 4), "visual_score": 0.0}
                    for entry in text_candidates.values()
                    if entry["text_score"] >= min_score
                ]
                ranked_matches.sort(
                    key=lambda x: x.get("rank_score", x["final_score"]),
                    reverse=True,
                )

            else:
                ranked_matches = self._fuse_hybrid_candidates(
                    visual_candidates=visual_candidates,
                    text_candidates=text_candidates,
                    image_weight=resolved_img_w,
                    text_weight=resolved_txt_w,
                    require_text_match=require_text_match,
                    min_score=min_score,
                    weights_cfg=cfg,
                )
            
            if hard_filters:
                ranked_matches = apply_hard_filters_to_matches(
                    ranked_matches, self.vector_index, hard_filters
                )

            final_matches = ranked_matches[:top_k]
            for m in final_matches:
                m.pop("bypass_threshold", None)
                m.pop("rank_score", None)

        finally:
            con.close()

        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(f"[SearchEngine] mode={search_mode} matches={len(final_matches)} retrieval={retrieval_ms:.2f} ms")

        query_analysis = self._summarize_query_analysis(extracted)
        query_analysis["weights_version"] = cfg.get("version", "default")
        query_analysis["retrieval_ms"] = retrieval_ms

        return {
            "search_mode": search_mode,
            "query_image": query_image_path,
            "text_query": text_query,
            "query_analysis": query_analysis,
            "total_matches": len(final_matches),
            "matches": final_matches,
        }

    @staticmethod
    def _fuse_hybrid_candidates(visual_candidates: Dict[int, Dict[str, Any]],
                                text_candidates: Dict[int, Dict[str, Any]],
                                image_weight: float,
                                text_weight: float,
                                require_text_match: bool,
                                min_score: float,
                                weights_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Fuses visual and text pools using learned cross-modal weights
        (dual_modality_hit + identity_plus_context) normalized to the active scale.
        """
        fw = weights_cfg["feature_weights"]
        cm = weights_cfg["pipeline_weights"]["cross_modal"]

        total_w = (image_weight + text_weight) or 1.0
        w_img = image_weight / total_w
        w_txt = text_weight / total_w

        anchor_scale = max(
            1e-6,
            float(fw.get("global_vec_sim", 1.0)) + float(fw.get("text_vec_sim", 1.0)),
        )
        w_dual = float(cm.get("dual_modality_bonus", fw.get("dual_modality_hit", 0.16))) / anchor_scale
        w_id_ctx = float(fw.get("identity_plus_context", 0.25)) / anchor_scale

        if require_text_match:
            all_ids = set(visual_candidates.keys()) & set(text_candidates.keys())
        else:
            all_ids = set(visual_candidates.keys()) | set(text_candidates.keys())

        fused: List[Dict[str, Any]] = []
        for img_id in all_ids:
            v_entry = visual_candidates.get(img_id)
            t_entry = text_candidates.get(img_id)

            v_score = v_entry["visual_score"] if v_entry else 0.0
            t_score = t_entry["text_score"] if t_entry else 0.0
            is_dual = bool(v_entry and t_entry)

            dual_boost = (w_dual * min(v_score, t_score) * 2.0) if (is_dual and t_score >= 0.35) else 0.0

            id_strength = 0.0
            if v_entry:
                for det in v_entry.get("matched_detections", []):
                    if str(det.get("route", "")).lower() in ("person", "character"):
                        id_strength = max(id_strength, float(det.get("similarity", 0.0)))
            id_ctx_boost = w_id_ctx * id_strength * t_score if (id_strength > 0.0 and t_score > 0.0) else 0.0

            raw_fused = (w_img * v_score) + (w_txt * t_score) + dual_boost + id_ctx_boost
            final_score = min(1.0, raw_fused)

            if final_score < min_score and not (v_entry and v_entry.get("bypass_threshold")):
                continue

            base = v_entry or t_entry
            reasons = list(dict.fromkeys(
                (v_entry.get("match_reasons", []) if v_entry else [])
                + (t_entry.get("match_reasons", []) if t_entry else [])
            ))

            fused.append({
                "image_id": img_id,
                "image_path": base["image_path"],
                "metadata": base["metadata"],
                "final_score": round(final_score, 4),
                "rank_score": raw_fused,
                "visual_score": round(v_score, 4),
                "text_score": round(t_score, 4),
                "dual_modality_hit": is_dual,
                "match_reasons": reasons,
                "matched_detections": v_entry.get("matched_detections", []) if v_entry else [],
                "text_details": t_entry.get("text_details") if t_entry else None,
            })

        fused.sort(key=lambda x: (x["dual_modality_hit"], x["rank_score"]), reverse=True)
        return fused

    @staticmethod
    def _summarize_query_analysis(extracted: Dict[str, Any]) -> Dict[str, Any]:
        """Strips raw embedding arrays so the returned search payload stays lightweight."""
        detected_objects = []
        for obj in extracted.get("detections", []):
            s2 = obj.get("stage2_result", {})
            detected_objects.append({
                "category": obj["category"],
                "bbox": obj["bbox"],
                "confidence": round(float(obj["confidence"]), 4),
                "identities": s2.get("identities", []),
                "character_names": s2.get("character_names", []),
                "tags": s2.get("tags", []),
                "description": s2.get("description", ""),
            })

        images = extracted.get("images", [])
        text_vecs = extracted.get("text_vectors", [])
        embed_dim = (
            len(images[0]["global_vector"])
            if images and images[0].get("global_vector")
            else (len(text_vecs[0]) if text_vecs else None)
        )

        return {
            "embedding_dim": embed_dim,
            "image_metadata": images[0]["metadata"] if images else None,
            "detected_objects": detected_objects,
            "text_expansion": extracted.get("text_expansion") or None,
        }