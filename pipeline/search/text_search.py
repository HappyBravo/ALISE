import sqlite3
from typing import Dict, Any, List, Optional, Set, Tuple

from .db_helpers import VectorIndex
from .weight_registry import WeightRegistry, DEFAULT_SCORING_CONFIG

GENERIC_STOP_TAGS = {"person", "people", "character", "characters", "object", "image", "photo", "picture"}


def _resolve_weights_cfg(weights_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(weights_cfg, dict) and "feature_weights" in weights_cfg:
        return weights_cfg
    try:
        return WeightRegistry().get_config()
    except Exception:
        return DEFAULT_SCORING_CONFIG


def score_text_candidates(con: Any,
                          text_expansion: Dict[str, Any],
                          text_vectors: List[List[float]],
                          raw_sim_floor: float,
                          candidate_limit: int,
                          weights_cfg: Optional[Dict[str, Any]] = None,
                          vector_index: Optional[VectorIndex] = None) -> Dict[int, Dict[str, Any]]:
    """
    Scores images against Qwen3-VL expanded tags, verbatim keywords (OCR/descriptions/names),
    dominant colors, target categories, named identities, and SigLIP 2 text embeddings
    using normalized trained weights.
    """
    if vector_index is None:
        raise ValueError("vector_index is required for optimized score_text_candidates().")

    cfg = _resolve_weights_cfg(weights_cfg)
    pw = cfg["pipeline_weights"]
    univ_w = pw["universal"]
    cm_w = pw["cross_modal"]
    person_w = pw["person"]
    char_w = pw["character"]

    tags = [t.strip().lower() for t in text_expansion.get("tags", []) if t.strip().lower() not in GENERIC_STOP_TAGS]
    keywords = [k.strip().lower() for k in text_expansion.get("keywords", []) if k.strip().lower() not in GENERIC_STOP_TAGS]
    colors = [c.strip().lower() for c in text_expansion.get("colors", []) if c and c.strip()]
    categories = [c.strip().lower() for c in text_expansion.get("categories", []) if c and c.strip()]

    # 1. Exact BLAS Vector Similarity across ALL images & detections (~3-8 ms)
    vec_sim_map: Dict[int, float] = vector_index.max_text_vector_sim_by_image(text_vectors) if text_vectors else {}

    # 2. Expanded Tag Overlap via indexed SQLite (Global + Local mappings)
    # img_id -> (matched_tag_count, tag_names_list, named_person_hit, named_char_hit)
    tag_map: Dict[int, Tuple[int, List[str], float, float]] = {}
    if tags and isinstance(con, sqlite3.Connection):
        tag_ph = ", ".join(["?"] * len(tags))
        rows = con.execute(
            f"""
            SELECT image_id, tag_id, tag_name, LOWER(COALESCE(tag_type, '')) AS tag_type
            FROM (
                SELECT itm.image_id, t.tag_id, t.tag_name, t.tag_type
                FROM image_tag_mapping itm
                JOIN tags t ON itm.tag_id = t.tag_id
                WHERE LOWER(t.tag_name) IN ({tag_ph})
                UNION ALL
                SELECT d.image_id, t.tag_id, t.tag_name, t.tag_type
                FROM detections d
                JOIN detection_tag_mapping dtm ON d.detection_id = dtm.detection_id
                JOIN tags t ON dtm.tag_id = t.tag_id
                WHERE LOWER(t.tag_name) IN ({tag_ph})
            )
            """,
            tags + tags
        ).fetchall()

        acc: Dict[int, Tuple[Set[int], Set[str], float, float]] = {}
        for img_id, tag_id, tag_name, tag_type in rows:
            entry = acc.get(img_id)
            if entry is None:
                entry = (set(), set(), 0.0, 0.0)
                acc[img_id] = entry
            t_ids, t_names, np_hit, nc_hit = entry
            t_ids.add(tag_id)
            t_names.add(tag_name)
            t_lower = (tag_name or "").lower()
            if tag_type == "person_identity" and not t_lower.startswith("unknown_face"):
                np_hit = 1.0
            elif tag_type in ("character_name", "character") and not t_lower.startswith("unknown_character"):
                nc_hit = 1.0
            acc[img_id] = (t_ids, t_names, np_hit, nc_hit)

        for img_id, (t_ids, t_names, np_hit, nc_hit) in acc.items():
            tag_map[img_id] = (len(t_ids), sorted(t_names), np_hit, nc_hit)

    # 3. Verbatim Keyword Matching (OCR / descriptions / tag names)
    kw_map: Dict[int, int] = {}
    if keywords and isinstance(con, sqlite3.Connection):
        kw_pats = [f"%{k}%" for k in keywords]
        desc_conds = " OR ".join(["LOWER(COALESCE(d.description, '')) LIKE ?"] * len(keywords))
        tag_conds = " OR ".join(["LOWER(t.tag_name) LIKE ?"] * len(keywords))

        rows = con.execute(
            f"""
            SELECT image_id, COUNT(*) AS kw_hits
            FROM (
                SELECT d.image_id
                FROM detections d
                WHERE d.description IS NOT NULL AND ({desc_conds})
                UNION ALL
                SELECT d.image_id
                FROM detections d
                JOIN detection_tag_mapping dtm ON d.detection_id = dtm.detection_id
                JOIN tags t ON dtm.tag_id = t.tag_id
                WHERE {tag_conds}
                UNION ALL
                SELECT itm.image_id
                FROM image_tag_mapping itm
                JOIN tags t ON itm.tag_id = t.tag_id
                WHERE {tag_conds}
            )
            GROUP BY image_id
            """,
            kw_pats + kw_pats + kw_pats
        ).fetchall()
        for img_id, hits in rows:
            kw_map[img_id] = int(hits)

    # 4. Category Hits via indexed SQLite
    cat_hits: Set[int] = set()
    if categories and isinstance(con, sqlite3.Connection):
        cat_ph = ", ".join(["?"] * len(categories))
        rows = con.execute(
            f"SELECT DISTINCT image_id FROM detections WHERE LOWER(category) IN ({cat_ph})",
            categories
        ).fetchall()
        cat_hits = {r[0] for r in rows}

    # 5. In-Memory Color Metadata Matching (< 1 ms)
    color_map: Dict[int, float] = vector_index.compute_color_scores(colors) if colors else {}

    # Gather ALL candidate image_ids passing ANY gate (fixes unordered LIMIT truncation bug)
    candidate_ids: Set[int] = set()
    for iid, sim in vec_sim_map.items():
        if sim >= raw_sim_floor:
            candidate_ids.add(iid)
    candidate_ids.update(tag_map.keys())
    candidate_ids.update(kw_map.keys())
    if colors:
        for iid, c_sim in color_map.items():
            if c_sim >= 0.50:
                candidate_ids.add(iid)

    if not candidate_ids:
        return {}

    # Dynamic weight distribution using learned RankNet weights normalized over active signals
    w_vec = float(cm_w.get("text_vector_weight", 0.30)) if text_vectors else 0.0
    w_tag = float(univ_w.get("tags_weight", 0.20)) if tags else 0.0
    w_kw = float(univ_w.get("description_weight", 0.18)) if keywords else 0.0
    w_col = float(univ_w.get("colors_weight", 0.10)) if colors else 0.0
    w_cat = float(univ_w.get("category_weight", 0.10)) if categories else 0.0

    total_w = (w_vec + w_tag + w_kw + w_col + w_cat) or 1.0
    w_vec, w_tag, w_kw, w_col, w_cat = (
        w_vec / total_w,
        w_tag / total_w,
        w_kw / total_w,
        w_col / total_w,
        w_cat / total_w,
    )

    w_named_person = float(person_w.get("named_identity_bonus", 0.35)) / total_w
    w_named_char = float(char_w.get("named_character_bonus", 0.32)) / total_w
    tag_norm_denom = float(max(1, min(len(tags), 3)))
    kw_denom = float(max(1, len(keywords)))

    results: List[Dict[str, Any]] = []
    for img_id in candidate_ids:
        img_info = vector_index.images.get(img_id)
        if not img_info:
            continue

        raw_vec = float(vec_sim_map.get(img_id, 0.0))
        t_cnt, t_names, named_p_hit, named_c_hit = tag_map.get(img_id, (0, [], 0.0, 0.0))
        kw_hits = kw_map.get(img_id, 0)
        col_sim = float(color_map.get(img_id, 0.0))
        cat_hit = 1.0 if img_id in cat_hits else 0.0

        # Calibrate SigLIP 2 text-image cosine (0.04..0.16) into [0.0, 1.0]
        norm_vec = max(0.0, min(1.0, (raw_vec - 0.04) / 0.12)) if raw_vec > 0 else 0.0
        norm_tag = min(1.0, float(t_cnt) / tag_norm_denom) if tags else 0.0
        norm_kw = min(1.0, float(kw_hits) / kw_denom) if keywords else 0.0
        norm_col = max(0.0, min(1.0, col_sim)) if colors else 0.0
        norm_cat = cat_hit

        named_bonus = (w_named_person * named_p_hit) + (w_named_char * named_c_hit)
        raw_text_score = (
            (w_vec * norm_vec)
            + (w_tag * norm_tag)
            + (w_kw * norm_kw)
            + (w_col * norm_col)
            + (w_cat * norm_cat)
            + named_bonus
        )
        text_score = min(1.0, raw_text_score)

        reasons = []
        if raw_vec >= raw_sim_floor:
            reasons.append(f"text_vector(raw={raw_vec:.2f}, norm={norm_vec:.2f})")
        if t_cnt > 0:
            reasons.append(f"tags({', '.join(t_names[:5])})")
        if kw_hits > 0:
            reasons.append(f"keywords(hits={kw_hits})")
        if col_sim > 0 and colors:
            reasons.append(f"color(sim={col_sim:.2f})")
        if cat_hit > 0:
            reasons.append("category_match")
        if named_p_hit > 0 or named_c_hit > 0:
            reasons.append("named_entity_match")

        results.append({
            "image_id": img_id,
            "image_path": img_info["image_path"],
            "metadata": img_info["metadata"],
            "text_score": round(text_score, 4),
            "rank_score": round(raw_text_score, 6),
            "text_details": {
                "raw_vector_sim": round(raw_vec, 4),
                "norm_vector_sim": round(norm_vec, 4),
                "matched_tags": t_names,
                "keyword_hits": int(kw_hits),
                "color_sim": round(col_sim, 4)
            },
            "match_reasons": reasons
        })

    results.sort(key=lambda x: x["rank_score"], reverse=True)
    return {item["image_id"]: item for item in results[:candidate_limit]}