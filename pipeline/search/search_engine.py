import os
from typing import Dict, Any, List, Optional

from .db_helpers import connect_duckdb_readonly
from .visual_search import score_visual_candidates
from .text_search import score_text_candidates


class SearchEngine:
    """
    Zero-write DuckDB search engine for ALICE.
    Consumes extracted in-memory features from ALICE_Orchestrator and ranks matching
    images across Image-Only, Text-Only, and Hybrid queries.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path

    def search(self,
               extracted: Dict[str, Any],
               query_image_path: Optional[str] = None,
               text_query: Optional[str] = None,
               min_score: float = 0.45,
               top_k: int = 12,
               require_text_match: bool = False,
               image_weight: float = 0.60,
               text_weight: float = 0.40,
               raw_visual_sim_floor: float = 0.50,
               raw_text_sim_floor: float = 0.06) -> Dict[str, Any]:
        if not self.db_path or not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Main SQLite database not found: {self.db_path}")

        has_image = bool(query_image_path and query_image_path.strip())
        has_text = bool(text_query and text_query.strip())
        search_mode = "hybrid" if (has_image and has_text) else ("image" if has_image else "text")

        con = connect_duckdb_readonly(self.db_path)
        candidate_pool_limit = max(top_k * 4, 40)

        try:
            visual_candidates: Dict[int, Dict[str, Any]] = {}
            text_candidates: Dict[int, Dict[str, Any]] = {}

            if has_image:
                visual_candidates = score_visual_candidates(
                    con=con,
                    image_record=extracted["images"][0] if extracted["images"] else {},
                    extracted_objects=extracted["detections"],
                    raw_sim_floor=raw_visual_sim_floor,
                    candidate_limit=candidate_pool_limit
                )

            if has_text:
                text_candidates = score_text_candidates(
                    con=con,
                    text_expansion=extracted["text_expansion"],
                    text_vectors=extracted["text_vectors"],
                    raw_sim_floor=raw_text_sim_floor,
                    candidate_limit=candidate_pool_limit
                )

            if search_mode == "image":
                ranked_matches = [
                    {**entry, "final_score": round(entry["visual_score"], 4), "text_score": 0.0}
                    for entry in visual_candidates.values()
                    if entry["visual_score"] >= min_score or entry.get("bypass_threshold", False)
                ]
                ranked_matches.sort(key=lambda x: x["final_score"], reverse=True)

            elif search_mode == "text":
                ranked_matches = [
                    {**entry, "final_score": round(entry["text_score"], 4), "visual_score": 0.0}
                    for entry in text_candidates.values()
                    if entry["text_score"] >= min_score
                ]
                ranked_matches.sort(key=lambda x: x["final_score"], reverse=True)

            else:
                ranked_matches = self._fuse_hybrid_candidates(
                    visual_candidates=visual_candidates,
                    text_candidates=text_candidates,
                    image_weight=image_weight,
                    text_weight=text_weight,
                    require_text_match=require_text_match,
                    min_score=min_score
                )

            final_matches = ranked_matches[:top_k]
            for m in final_matches:
                m.pop("bypass_threshold", None)

        finally:
            con.close()

        return {
            "search_mode": search_mode,
            "query_image": query_image_path,
            "text_query": text_query,
            "query_analysis": self._summarize_query_analysis(extracted),
            "total_matches": len(final_matches),
            "matches": final_matches
        }

    @staticmethod
    def _fuse_hybrid_candidates(visual_candidates: Dict[int, Dict[str, Any]],
                                text_candidates: Dict[int, Dict[str, Any]],
                                image_weight: float,
                                text_weight: float,
                                require_text_match: bool,
                                min_score: float) -> List[Dict[str, Any]]:
        """Fuses visual and text pools with a dual-modality synergy boost."""
        total_w = (image_weight + text_weight) or 1.0
        w_img = image_weight / total_w
        w_txt = text_weight / total_w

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

            # synergy = 0.15 if (v_entry and t_entry) else 0.0
            synergy = (0.18 * t_score) if (v_entry and t_entry and t_score >= 0.45) else 0.0
            final_score = min(1.0, (w_img * v_score) + (w_txt * t_score) + synergy)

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
                "visual_score": round(v_score, 4),
                "text_score": round(t_score, 4),
                "dual_modality_hit": bool(v_entry and t_entry),
                "match_reasons": reasons,
                "matched_detections": v_entry.get("matched_detections", []) if v_entry else [],
                "text_details": t_entry.get("text_details") if t_entry else None
            })

        fused.sort(key=lambda x: (x["dual_modality_hit"], x["final_score"]), reverse=True)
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
                "description": s2.get("description", "")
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
            "text_expansion": extracted.get("text_expansion") or None
        }