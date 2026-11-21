import os
import json
from typing import Dict, Any, List, Optional

import duckdb

from .db_helpers import build_color_match_sql
from .weight_registry import WeightRegistry, DEFAULT_SCORING_CONFIG


def _resolve_weights_cfg(weights_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(weights_cfg, dict) and "feature_weights" in weights_cfg:
        return weights_cfg
    try:
        return WeightRegistry().get_config()
    except Exception:
        return DEFAULT_SCORING_CONFIG


def score_text_candidates(con: duckdb.DuckDBPyConnection,
                          text_expansion: Dict[str, Any],
                          text_vectors: List[List[float]],
                          raw_sim_floor: float,
                          candidate_limit: int,
                          weights_cfg: Optional[Dict[str, Any]] = None) -> Dict[int, Dict[str, Any]]:
    """
    Scores images against Qwen3-VL expanded tags, verbatim keywords (OCR/descriptions/names),
    dominant colors in images.metadata, target categories, named identities, and SigLIP 2
    text embeddings using normalized trained weights.
    """
    cfg = _resolve_weights_cfg(weights_cfg)
    pw = cfg["pipeline_weights"]
    univ_w = pw["universal"]
    cm_w = pw["cross_modal"]
    person_w = pw["person"]
    char_w = pw["character"]

    GENERIC_STOP_TAGS = {"person", "people", "character", "characters", "object", "image", "photo", "picture"}

    tags = [t for t in text_expansion.get("tags", []) if t.strip().lower() not in GENERIC_STOP_TAGS]
    keywords = [k for k in text_expansion.get("keywords", []) if k.strip().lower() not in GENERIC_STOP_TAGS]
    colors = text_expansion.get("colors", [])
    categories = text_expansion.get("categories", [])

    params: List[Any] = []

    # 1. Semantic Vector CTE (Global + Local SigLIP 2 Embeddings)
    if text_vectors:
        vec_dim = len(text_vectors[0])
        global_sims = [
            f"list_cosine_similarity(CAST(json(i.global_vector) AS FLOAT[{vec_dim}]), CAST(? AS FLOAT[{vec_dim}]))"
            for _ in text_vectors
        ]
        local_sims = [
            f"list_cosine_similarity(CAST(json(d.local_vector) AS FLOAT[{vec_dim}]), CAST(? AS FLOAT[{vec_dim}]))"
            for _ in text_vectors
        ]
        global_expr = global_sims[0] if len(global_sims) == 1 else f"GREATEST({', '.join(global_sims)})"
        local_expr = local_sims[0] if len(local_sims) == 1 else f"GREATEST({', '.join(local_sims)})"

        vec_cte = f"""
            vector_scores AS (
                SELECT image_id, MAX(sim) AS vector_sim
                FROM (
                    SELECT i.image_id, {global_expr} AS sim
                    FROM sqlite_db.images i
                    WHERE i.global_vector IS NOT NULL
                      AND i.global_vector != '[]'
                      AND json_array_length(json(i.global_vector)) = {vec_dim}
                    UNION ALL
                    SELECT d.image_id, {local_expr} AS sim
                    FROM sqlite_db.detections d
                    WHERE d.local_vector IS NOT NULL
                      AND d.local_vector != '[]'
                      AND json_array_length(json(d.local_vector)) = {vec_dim}
                )
                GROUP BY image_id
            )
        """
        params.extend(text_vectors)
        params.extend(text_vectors)
    else:
        vec_cte = "vector_scores AS (SELECT NULL::INTEGER AS image_id, 0.0::DOUBLE AS vector_sim WHERE FALSE)"

    # 2. Expanded Tag Overlap CTE (Global + Local mappings, tracking named person/character hits)
    if tags:
        tag_ph = ", ".join(["?"] * len(tags))
        tag_cte = f"""
            tag_scores AS (
                SELECT
                    image_id,
                    COUNT(DISTINCT tag_id) AS matched_tags,
                    LIST(DISTINCT tag_name) AS tag_names,
                    MAX(CASE WHEN tag_type = 'person_identity' AND LOWER(tag_name) NOT LIKE 'unknown_face%' THEN 1.0 ELSE 0.0 END) AS named_person_hit,
                    MAX(CASE WHEN tag_type = 'character' AND LOWER(tag_name) NOT LIKE 'unknown_character%' THEN 1.0 ELSE 0.0 END) AS named_char_hit
                FROM (
                    SELECT itm.image_id, t.tag_id, t.tag_name, LOWER(COALESCE(t.tag_type, '')) AS tag_type
                    FROM sqlite_db.image_tag_mapping itm
                    JOIN sqlite_db.tags t ON itm.tag_id = t.tag_id
                    WHERE LOWER(t.tag_name) IN ({tag_ph})
                    UNION ALL
                    SELECT d.image_id, t.tag_id, t.tag_name, LOWER(COALESCE(t.tag_type, '')) AS tag_type
                    FROM sqlite_db.detections d
                    JOIN sqlite_db.detection_tag_mapping dtm ON d.detection_id = dtm.detection_id
                    JOIN sqlite_db.tags t ON dtm.tag_id = t.tag_id
                    WHERE LOWER(t.tag_name) IN ({tag_ph})
                )
                GROUP BY image_id
            )
        """
        params.extend(tags)
        params.extend(tags)
    else:
        tag_cte = """
            tag_scores AS (
                SELECT
                    NULL::INTEGER AS image_id,
                    0 AS matched_tags,
                    []::VARCHAR[] AS tag_names,
                    0.0::DOUBLE AS named_person_hit,
                    0.0::DOUBLE AS named_char_hit
                WHERE FALSE
            )
        """

    # 3. Verbatim Keyword CTE (Matches OCR text / Qwen descriptions / partial names)
    if keywords:
        desc_conds = " OR ".join(["COALESCE(d.description, '') ILIKE ?"] * len(keywords))
        tag_conds = " OR ".join(["t.tag_name ILIKE ?"] * len(keywords))
        kw_cte = f"""
            keyword_scores AS (
                SELECT image_id, COUNT(*) AS kw_hits
                FROM (
                    SELECT d.image_id
                    FROM sqlite_db.detections d
                    WHERE {desc_conds}
                    UNION ALL
                    SELECT d.image_id
                    FROM sqlite_db.detections d
                    JOIN sqlite_db.detection_tag_mapping dtm ON d.detection_id = dtm.detection_id
                    JOIN sqlite_db.tags t ON dtm.tag_id = t.tag_id
                    WHERE {tag_conds}
                )
                GROUP BY image_id
            )
        """
        kw_pats = [f"%{k}%" for k in keywords]
        params.extend(kw_pats)
        params.extend(kw_pats)
    else:
        kw_cte = "keyword_scores AS (SELECT NULL::INTEGER AS image_id, 0 AS kw_hits WHERE FALSE)"

    # 4. Category Match CTE
    if categories:
        cat_ph = ", ".join(["?"] * len(categories))
        cat_cte = f"""
            cat_scores AS (
                SELECT DISTINCT d.image_id, 1.0 AS cat_hit
                FROM sqlite_db.detections d
                WHERE LOWER(d.category) IN ({cat_ph})
            )
        """
        params.extend(categories)
    else:
        cat_cte = "cat_scores AS (SELECT NULL::INTEGER AS image_id, 0.0::DOUBLE AS cat_hit WHERE FALSE)"

    # 5. Color Metadata Expression (evaluated once inside base_candidates CTE)
    color_sql, color_params = build_color_match_sql(colors, alias="i")
    params.extend(color_params)

    color_filter = "OR color_sim >= 0.50" if colors else ""

    sql = f"""
        WITH {vec_cte},
             {tag_cte},
             {kw_cte},
             {cat_cte},
             base_candidates AS (
                SELECT
                    i.image_id,
                    dir.dir_path,
                    i.file_name,
                    i.metadata,
                    COALESCE(v.vector_sim, 0.0) AS raw_vec_sim,
                    COALESCE(t.matched_tags, 0) AS matched_tags,
                    COALESCE(t.tag_names, []) AS matched_tag_names,
                    COALESCE(t.named_person_hit, 0.0) AS named_person_hit,
                    COALESCE(t.named_char_hit, 0.0) AS named_char_hit,
                    COALESCE(k.kw_hits, 0) AS kw_hits,
                    {color_sql} AS color_sim,
                    COALESCE(c.cat_hit, 0.0) AS cat_hit
                FROM sqlite_db.images i
                JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
                LEFT JOIN vector_scores v ON i.image_id = v.image_id
                LEFT JOIN tag_scores t ON i.image_id = t.image_id
                LEFT JOIN keyword_scores k ON i.image_id = k.image_id
                LEFT JOIN cat_scores c ON i.image_id = c.image_id
             )
        SELECT *
        FROM base_candidates
        WHERE raw_vec_sim >= ?
           OR matched_tags > 0
           OR kw_hits > 0
           {color_filter}
        LIMIT ?;
    """
    params.extend([raw_sim_floor, candidate_limit * 3])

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

    # Named entity bonus scaled proportionally to the active signal sum
    w_named_person = float(person_w.get("named_identity_bonus", 0.35)) / total_w
    w_named_char = float(char_w.get("named_character_bonus", 0.32)) / total_w

    tag_norm_denom = float(max(1, min(len(tags), 3)))
    results: Dict[int, Dict[str, Any]] = {}

    for (
        img_id, d_path, f_name, meta_raw, raw_vec,
        t_cnt, t_names, named_p_hit, named_c_hit, kw_hits, col_sim, cat_hit
    ) in con.execute(sql, params).fetchall():
        # Calibrate SigLIP 2 text-image cosine (0.04..0.16) into [0.0, 1.0]
        norm_vec = max(0.0, min(1.0, (float(raw_vec) - 0.04) / 0.12)) if raw_vec > 0 else 0.0
        norm_tag = min(1.0, float(t_cnt) / tag_norm_denom) if tags else 0.0
        norm_kw = min(1.0, float(kw_hits) / float(max(1, len(keywords)))) if keywords else 0.0
        norm_col = max(0.0, min(1.0, float(col_sim))) if colors else 0.0
        norm_cat = 1.0 if cat_hit > 0 else 0.0

        named_bonus = (w_named_person * float(named_p_hit)) + (w_named_char * float(named_c_hit))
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

        results[img_id] = {
            "image_id": img_id,
            "image_path": os.path.join(d_path, f_name),
            "metadata": json.loads(meta_raw) if meta_raw else {},
            "text_score": round(text_score, 4),
            "rank_score": round(raw_text_score, 6),
            "text_details": {
                "raw_vector_sim": round(float(raw_vec), 4),
                "norm_vector_sim": round(norm_vec, 4),
                "matched_tags": list(t_names),
                "keyword_hits": int(kw_hits),
                "color_sim": round(float(col_sim), 4)
            },
            "match_reasons": reasons
        }

    top_items = sorted(results.values(), key=lambda x: x["rank_score"], reverse=True)[:candidate_limit]
    return {item["image_id"]: item for item in top_items}