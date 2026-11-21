import os
import json
import logging
from typing import Dict, Any, List, Optional, Tuple

import duckdb

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

from .db_helpers import extract_color_terms, build_color_match_sql
from .weight_registry import WeightRegistry, DEFAULT_SCORING_CONFIG

logger = logging.getLogger(__name__)

MIN_NATURE_CONFIDENCE = 0.40
MIN_IMAGE_PX = 45


def _resolve_weights_cfg(weights_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(weights_cfg, dict) and "feature_weights" in weights_cfg:
        return weights_cfg
    try:
        return WeightRegistry().get_config()
    except Exception:
        return DEFAULT_SCORING_CONFIG


def _parse_metadata(meta_raw: Any) -> Dict[str, Any]:
    if isinstance(meta_raw, dict):
        return meta_raw
    if isinstance(meta_raw, str) and meta_raw.strip():
        try:
            return json.loads(meta_raw)
        except json.JSONDecodeError:
            return {}
    return {}


def _get_image_size(record_or_meta: Any, image_path: Optional[str] = None) -> Tuple[Optional[int], Optional[int]]:
    """Extracts (width, height) from record/metadata, falling back to image header inspection."""
    data = _parse_metadata(record_or_meta)
    meta = _parse_metadata(data.get("metadata")) if "metadata" in data else data

    for source in (data, meta):
        w = source.get("width") or source.get("image_width")
        h = source.get("height") or source.get("image_height")
        if w is not None and h is not None:
            try:
                return int(w), int(h)
            except (TypeError, ValueError):
                pass

    resolved_path = image_path or data.get("image_path")
    if not resolved_path and data.get("dir_path") and data.get("file_name"):
        resolved_path = os.path.join(data["dir_path"], data["file_name"])

    if resolved_path and PILImage is not None and os.path.isfile(resolved_path):
        try:
            with PILImage.open(resolved_path) as im:
                return int(im.width), int(im.height)
        except Exception:
            pass

    return None, None


def _is_small_dimensions(width: Optional[int], height: Optional[int], min_px: int = MIN_IMAGE_PX) -> bool:
    return width is not None and height is not None and (width < min_px or height < min_px)


def _get_bbox_size(bbox: Any) -> Tuple[Optional[float], Optional[float]]:
    if isinstance(bbox, str):
        try:
            bbox = json.loads(bbox)
        except json.JSONDecodeError:
            return None, None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        w = float(bbox[2]) - float(bbox[0])
        h = float(bbox[3]) - float(bbox[1])
        return w, h
    return None, None


def _is_small_bbox(bbox: Any, min_px: int = MIN_IMAGE_PX) -> bool:
    w, h = _get_bbox_size(bbox)
    return w is not None and h is not None and (w < min_px or h < min_px)


def _ensure_candidate(candidates: Dict[int, Dict[str, Any]],
                      image_id: int,
                      dir_path: str,
                      file_name: str,
                      meta_raw: Optional[str]) -> Dict[str, Any]:
    if image_id not in candidates:
        candidates[image_id] = {
            "image_id": image_id,
            "image_path": os.path.join(dir_path, file_name),
            "metadata": _parse_metadata(meta_raw),
            "global_score": 0.0,
            "local_scores": [],
            "match_reasons": [],
            "matched_detections": [],
            "bypass_threshold": False,
            "high_conf_identity": False
        }
    return candidates[image_id]


def _search_global_scene(con: duckdb.DuckDBPyConnection,
                         candidates: Dict[int, Dict[str, Any]],
                         image_record: Dict[str, Any],
                         raw_sim_floor: float,
                         candidate_limit: int,
                         univ_weights: Dict[str, float]) -> bool:
    """Matches whole-image SigLIP 2 embeddings combined with dominant color metadata using trained weights."""
    global_vec = image_record.get("global_vector") or []
    if not global_vec:
        return False

    q_w, q_h = _get_image_size(image_record)
    if _is_small_dimensions(q_w, q_h):
        msg = (
            f"[visual_scorer] Ignoring query global_image ({q_w}x{q_h} px < {MIN_IMAGE_PX} px); "
            "scoring with local detections only."
        )
        logger.info(msg)
        print(msg)
        return False

    # Normalize learned global_vector_weight vs colors_weight into [0, 1]
    raw_g_w = float(univ_weights.get("global_vector_weight", 0.35))
    raw_c_w = float(univ_weights.get("colors_weight", 0.10))
    gc_denom = (raw_g_w + raw_c_w) or 1.0
    w_glob = raw_g_w / gc_denom
    w_col = raw_c_w / gc_denom

    vec_dim = len(global_vec)
    query_colors = extract_color_terms(image_record.get("metadata"))
    color_sql, color_params = build_color_match_sql(query_colors, alias="i")

    sql = f"""
        SELECT
            i.image_id,
            dir.dir_path,
            i.file_name,
            i.metadata,
            list_cosine_similarity(
                CAST(json(i.global_vector) AS FLOAT[{vec_dim}]),
                CAST(? AS FLOAT[{vec_dim}])
            ) AS global_sim,
            {color_sql} AS color_sim
        FROM sqlite_db.images i
        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
        WHERE i.global_vector IS NOT NULL
          AND i.global_vector != '[]'
          AND json_array_length(json(i.global_vector)) = {vec_dim}
        ORDER BY (? * global_sim + ? * color_sim) DESC
        LIMIT ?;
    """
    rows = con.execute(
        sql,
        [global_vec] + color_params + [w_glob, w_col, candidate_limit]
    ).fetchall()

    for img_id, d_path, f_name, meta_raw, g_sim, c_sim in rows:
        full_path = os.path.join(d_path, f_name)
        cand_w, cand_h = _get_image_size(meta_raw, full_path)
        if _is_small_dimensions(cand_w, cand_h):
            logger.info(
                f"[visual_scorer] Ignoring candidate global_image '{f_name}' "
                f"(image_id={img_id}, {cand_w}x{cand_h} px < {MIN_IMAGE_PX} px)."
            )
            continue

        raw_g = float(g_sim)
        if raw_g < raw_sim_floor:
            continue

        # Calibrate SigLIP 2 global image cosine (0.45..1.00 -> 0.0..1.0)
        norm_g = max(0.0, min(1.0, (raw_g - 0.45) / 0.55))
        c_sim = max(0.0, float(c_sim))
        combined = (w_glob * norm_g + w_col * c_sim) if query_colors else norm_g

        if combined >= 0.10:
            entry = _ensure_candidate(candidates, img_id, d_path, f_name, meta_raw)
            entry["global_score"] = round(combined, 4)
            entry["match_reasons"].append(f"global_scene(raw={raw_g:.2f}, norm={norm_g:.2f}, color={c_sim:.2f})")

    return True


def _search_character(con: duckdb.DuckDBPyConnection,
                      candidates: Dict[int, Dict[str, Any]],
                      s2_data: Dict[str, Any],
                      raw_sim_floor: float,
                      candidate_limit: int,
                      char_weights: Dict[str, float],
                      strong_char_thresh: float) -> None:
    """Route A: Coarse Danbooru tag filter + CAFormer cosine similarity + learned character name bonus."""
    query_vec = s2_data.get("caformer_vector")
    if not query_vec:
        return

    caf_w = max(1e-6, float(char_weights.get("caformer_vector_weight", 0.42)))
    name_w = float(char_weights.get("named_character_bonus", 0.32))
    # Scale named character bonus proportionally to CAFormer weight (~0.087 with trained weights)
    name_bonus_val = round(min(0.20, 0.22 * (name_w / caf_w)), 4)

    vec_dim = len(query_vec)
    char_sim_floor = min(raw_sim_floor, 0.45)
    known_names = [
        n.lower() for n in s2_data.get("character_names", [])
        if not n.lower().startswith("unknown_character")
    ]
    trait_tags = [
        tag.lower()
        for tag_list in s2_data.get("classified_tags", {}).values()
        for tag in tag_list
    ]
    search_tags = list(dict.fromkeys(known_names + trait_tags))

    if search_tags:
        placeholders = ", ".join(["?"] * len(search_tags))
        name_bonus_sql = "0.0"
        name_params: List[Any] = []
        if known_names:
            name_ph = ", ".join(["?"] * len(known_names))
            name_bonus_sql = f"""
                CASE WHEN EXISTS (
                    SELECT 1 FROM sqlite_db.detection_tag_mapping nm
                    JOIN sqlite_db.tags nt ON nm.tag_id = nt.tag_id
                    WHERE nm.detection_id = c.detection_id
                      AND LOWER(nt.tag_name) IN ({name_ph})
                ) THEN ? ELSE 0.0 END
            """
            name_params = known_names + [name_bonus_val]

        sql = f"""
            WITH tag_candidates AS (
                SELECT d.detection_id
                FROM sqlite_db.detections d
                JOIN sqlite_db.detection_tag_mapping m ON d.detection_id = m.detection_id
                JOIN sqlite_db.tags t ON m.tag_id = t.tag_id
                WHERE LOWER(d.category) = 'character'
                  AND d.caformer_vector IS NOT NULL
                  AND d.caformer_vector != '[]'
                  AND json_array_length(json(d.caformer_vector)) = {vec_dim}
                  AND LOWER(t.tag_name) IN ({placeholders})
                GROUP BY d.detection_id
            ),
            candidate_pool AS (
                SELECT * FROM sqlite_db.detections
                WHERE detection_id IN (SELECT detection_id FROM tag_candidates)
                UNION ALL
                SELECT * FROM sqlite_db.detections
                WHERE NOT EXISTS (SELECT 1 FROM tag_candidates)
                  AND LOWER(category) = 'character'
                  AND caformer_vector IS NOT NULL
                  AND caformer_vector != '[]'
                  AND json_array_length(json(caformer_vector)) = {vec_dim}
            ),
            scored AS (
                SELECT
                    c.image_id,
                    dir.dir_path,
                    i.file_name,
                    i.metadata,
                    c.detection_id,
                    c.bbox,
                    list_cosine_similarity(
                        CAST(json(c.caformer_vector) AS FLOAT[{vec_dim}]),
                        CAST(? AS FLOAT[{vec_dim}])
                    ) AS similarity,
                    {name_bonus_sql} AS name_bonus
                FROM candidate_pool c
                JOIN sqlite_db.images i ON c.image_id = i.image_id
                JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
                WHERE similarity >= ?
            )
            SELECT image_id, dir_path, file_name, metadata, detection_id, bbox, similarity, name_bonus
            FROM scored
            ORDER BY (similarity + name_bonus) DESC
            LIMIT ?;
        """
        params = search_tags + [query_vec] + name_params + [char_sim_floor, candidate_limit]
    else:
        sql = f"""
            SELECT
                d.image_id,
                dir.dir_path,
                i.file_name,
                i.metadata,
                d.detection_id,
                d.bbox,
                list_cosine_similarity(
                    CAST(json(d.caformer_vector) AS FLOAT[{vec_dim}]),
                    CAST(? AS FLOAT[{vec_dim}])
                ) AS similarity,
                0.0 AS name_bonus
            FROM sqlite_db.detections d
            JOIN sqlite_db.images i ON d.image_id = i.image_id
            JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
            WHERE LOWER(d.category) = 'character'
              AND d.caformer_vector IS NOT NULL
              AND d.caformer_vector != '[]'
              AND json_array_length(json(d.caformer_vector)) = {vec_dim}
              AND similarity >= ?
            ORDER BY similarity DESC
            LIMIT ?;
        """
        params = [query_vec, char_sim_floor, candidate_limit]

    for img_id, d_path, f_name, meta_raw, det_id, bbox_raw, sim, bonus in con.execute(sql, params).fetchall():
        full_path = os.path.join(d_path, f_name)
        cand_w, cand_h = _get_image_size(meta_raw, full_path)
        if _is_small_dimensions(cand_w, cand_h):
            logger.info(
                f"[visual_scorer] Ignoring candidate image '{f_name}' "
                f"(image_id={img_id}, {cand_w}x{cand_h} px < {MIN_IMAGE_PX} px)."
            )
            continue

        db_bbox = json.loads(bbox_raw)
        if _is_small_bbox(db_bbox):
            bw, bh = _get_bbox_size(db_bbox)
            logger.info(
                f"[visual_scorer] Ignoring small character local_image detection_id={det_id} "
                f"in '{f_name}' ({bw:.0f}x{bh:.0f} px < {MIN_IMAGE_PX} px)."
            )
            continue

        raw_sim = float(sim)
        is_strong_char = raw_sim >= strong_char_thresh

        if is_strong_char:
            denom = max(0.05, 1.0 - strong_char_thresh)
            scaled = 0.78 + 0.22 * ((raw_sim - strong_char_thresh) / denom)
            score = min(1.0, scaled + float(bonus))
        else:
            score = min(1.0, max(0.0, raw_sim + float(bonus)))

        entry = _ensure_candidate(candidates, img_id, d_path, f_name, meta_raw)
        entry["local_scores"].append(score)
        if is_strong_char:
            entry["high_conf_identity"] = True
            entry["bypass_threshold"] = True
            entry["match_reasons"].append(f"character_strong(sim={raw_sim:.2f})")
        else:
            entry["match_reasons"].append(f"character(sim={raw_sim:.2f})")

        entry["matched_detections"].append({
            "route": "character",
            "detection_id": det_id,
            "bbox": db_bbox,
            "similarity": round(raw_sim, 4),
            "high_confidence": is_strong_char
        })


def _search_person(con: duckdb.DuckDBPyConnection,
                   candidates: Dict[int, Dict[str, Any]],
                   s2_data: Dict[str, Any],
                   candidate_limit: int,
                   person_weights: Dict[str, float],
                   strong_person_thresh: float) -> None:
    """Route B: Matches verified biometric identities from PersonPipeline.search_crop()."""
    identity_scores: Dict[str, float] = {}
    for fm in s2_data.get("face_matches", []):
        for cand in fm.get("candidates", []):
            name_l = cand["identity"].lower()
            identity_scores[name_l] = max(identity_scores.get(name_l, 0.0), float(cand["similarity"]))

    if not identity_scores:
        return

    arc_w = max(1e-6, float(person_weights.get("arcface_vector_weight", 0.45)))
    named_w = float(person_weights.get("named_identity_bonus", 0.35))
    named_bonus_val = min(0.12, 0.12 * (named_w / arc_w))

    names = list(identity_scores.keys())
    placeholders = ", ".join(["?"] * len(names))
    sql = f"""
        SELECT
            d.image_id,
            dir.dir_path,
            i.file_name,
            i.metadata,
            d.detection_id,
            d.bbox,
            LIST(DISTINCT LOWER(t.tag_name)) AS matched_identities
        FROM sqlite_db.detections d
        JOIN sqlite_db.detection_tag_mapping m ON d.detection_id = m.detection_id
        JOIN sqlite_db.tags t ON m.tag_id = t.tag_id
        JOIN sqlite_db.images i ON d.image_id = i.image_id
        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
        WHERE LOWER(d.category) = 'person'
          AND LOWER(t.tag_name) IN ({placeholders})
        GROUP BY d.image_id, dir.dir_path, i.file_name, i.metadata, d.detection_id, d.bbox
        LIMIT ?;
    """
    rows = con.execute(sql, names + [candidate_limit]).fetchall()
    for img_id, d_path, f_name, meta_raw, det_id, bbox_raw, matched_names in rows:
        full_path = os.path.join(d_path, f_name)
        cand_w, cand_h = _get_image_size(meta_raw, full_path)
        if _is_small_dimensions(cand_w, cand_h):
            logger.info(
                f"[visual_scorer] Ignoring candidate image '{f_name}' "
                f"(image_id={img_id}, {cand_w}x{cand_h} px < {MIN_IMAGE_PX} px)."
            )
            continue

        db_bbox = json.loads(bbox_raw)
        if _is_small_bbox(db_bbox):
            bw, bh = _get_bbox_size(db_bbox)
            logger.info(
                f"[visual_scorer] Ignoring small person local_image detection_id={det_id} "
                f"in '{f_name}' ({bw:.0f}x{bh:.0f} px < {MIN_IMAGE_PX} px)."
            )
            continue

        best_arcface = max(identity_scores.get(n, 0.0) for n in matched_names)
        is_strong_face = best_arcface >= strong_person_thresh
        has_named = any(not n.startswith("unknown_face") for n in matched_names)
        bonus = named_bonus_val if has_named else 0.0

        if is_strong_face:
            denom = max(0.05, 1.0 - strong_person_thresh)
            calibrated = min(1.0, 0.82 + 0.18 * ((best_arcface - strong_person_thresh) / denom) + bonus)
        else:
            calibrated = min(1.0, 0.50 + 0.50 * best_arcface + bonus)

        entry = _ensure_candidate(candidates, img_id, d_path, f_name, meta_raw)
        entry["local_scores"].append(calibrated)
        entry["bypass_threshold"] = True
        if is_strong_face:
            entry["high_conf_identity"] = True
            entry["match_reasons"].append(f"person_strong({','.join(matched_names)}, arcface={best_arcface:.2f})")
        else:
            entry["match_reasons"].append(f"person({','.join(matched_names)}, arcface={best_arcface:.2f})")

        entry["matched_detections"].append({
            "route": "person",
            "detection_id": det_id,
            "bbox": db_bbox,
            "matched_identities": matched_names,
            "similarity": round(best_arcface, 4),
            "high_confidence": is_strong_face
        })


def _search_universal(con: duckdb.DuckDBPyConnection,
                      candidates: Dict[int, Dict[str, Any]],
                      obj: Dict[str, Any],
                      s2_data: Dict[str, Any],
                      raw_sim_floor: float,
                      candidate_limit: int,
                      univ_weights: Dict[str, float],
                      min_nature_conf: float) -> None:
    """Route C: SigLIP 2 local crop vector similarity + Qwen3-VL tag overlap using trained weights."""
    local_vec = obj.get("local_vector") or obj.get("owl_vector") or []
    if not local_vec:
        return

    # Skip tiny query crops (< 45x45 px) that produce flat-color embedding collisions
    bbox = obj.get("bbox") or [0, 0, 0, 0]
    if _is_small_bbox(bbox):
        bw, bh = _get_bbox_size(bbox)
        msg = f"[visual_scorer] Ignoring small query local_image crop ({bw:.0f}x{bh:.0f} px < {MIN_IMAGE_PX} px)."
        logger.info(msg)
        print(msg)
        return

    # Normalize learned local_crop_vector_weight vs tags_weight into [0, 1]
    raw_crop_w = float(univ_weights.get("local_crop_vector_weight", 0.22))
    raw_tag_w = float(univ_weights.get("tags_weight", 0.20))
    raw_cat_w = float(univ_weights.get("category_weight", 0.10))
    ct_denom = (raw_crop_w + raw_tag_w) or 1.0
    w_crop = raw_crop_w / ct_denom
    w_tag = raw_tag_w / ct_denom
    cat_bonus_val = round(min(0.10, 0.25 * (raw_cat_w / ct_denom)), 4)

    vec_dim = len(local_vec)
    crop_sim_floor = max(raw_sim_floor, 0.65)
    raw_cat = obj["category"].lower()
    norm_category = s2_data.get("category", obj["category"]).lower()
    tags_list = [t.lower() for t in s2_data.get("tags", []) if t]

    if tags_list:
        tag_ph = ", ".join(["?"] * len(tags_list))
        tag_cte = f"""
            tag_hits AS (
                SELECT m.detection_id, COUNT(DISTINCT t.tag_id) AS matched_tag_count
                FROM sqlite_db.detection_tag_mapping m
                JOIN sqlite_db.tags t ON m.tag_id = t.tag_id
                WHERE LOWER(t.tag_name) IN ({tag_ph})
                GROUP BY m.detection_id
            )
        """
        tag_params: List[Any] = tags_list
        tag_denom = float(max(1, min(len(tags_list), 5)))
    else:
        tag_cte = "tag_hits AS (SELECT NULL::INTEGER AS detection_id, 0 AS matched_tag_count WHERE FALSE)"
        tag_params = []
        tag_denom = 1.0

    nature_conf_sql = (
        f"AND (LOWER(d.category) != 'nature' OR d.confidence >= {float(min_nature_conf)})"
    )

    sql = f"""
        WITH {tag_cte}
        SELECT
            d.image_id,
            dir.dir_path,
            i.file_name,
            i.metadata,
            d.detection_id,
            d.bbox,
            list_cosine_similarity(
                CAST(json(d.local_vector) AS FLOAT[{vec_dim}]),
                CAST(? AS FLOAT[{vec_dim}])
            ) AS crop_sim,
            COALESCE(th.matched_tag_count, 0) AS tag_count,
            CASE WHEN LOWER(d.category) IN (?, ?) THEN ? ELSE 0.0 END AS cat_bonus
        FROM sqlite_db.detections d
        JOIN sqlite_db.images i ON d.image_id = i.image_id
        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
        LEFT JOIN tag_hits th ON d.detection_id = th.detection_id
        WHERE d.local_vector IS NOT NULL
          AND d.local_vector != '[]'
          AND json_array_length(json(d.local_vector)) = {vec_dim} {nature_conf_sql}
          AND (crop_sim >= ? OR COALESCE(th.matched_tag_count, 0) > 0)
        ORDER BY (? * crop_sim + ? * LEAST(tag_count / {tag_denom}, 1.0) + cat_bonus) DESC
        LIMIT ?;
    """
    params = (
        tag_params
        + [local_vec, raw_cat, norm_category, cat_bonus_val, crop_sim_floor, w_crop, w_tag, candidate_limit]
    )

    for img_id, d_path, f_name, meta_raw, det_id, bbox_raw, raw_o, t_cnt, c_bonus in con.execute(sql, params).fetchall():
        full_path = os.path.join(d_path, f_name)
        cand_w, cand_h = _get_image_size(meta_raw, full_path)
        if _is_small_dimensions(cand_w, cand_h):
            logger.info(
                f"[visual_scorer] Ignoring candidate image '{f_name}' "
                f"(image_id={img_id}, {cand_w}x{cand_h} px < {MIN_IMAGE_PX} px)."
            )
            continue

        db_bbox = json.loads(bbox_raw)
        if _is_small_bbox(db_bbox):
            bw, bh = _get_bbox_size(db_bbox)
            logger.info(
                f"[visual_scorer] Ignoring small local_image detection_id={det_id} "
                f"in '{f_name}' ({bw:.0f}x{bh:.0f} px < {MIN_IMAGE_PX} px)."
            )
            continue

        raw_o = float(raw_o)
        # Stricter calibration for SigLIP 2 object crops (0.55..1.00 -> 0.0..1.0)
        norm_o = max(0.0, min(1.0, (raw_o - 0.55) / 0.45))
        tag_ratio = min(float(t_cnt) / tag_denom, 1.0) if tags_list else 0.0
        score = min(
            1.0,
            (w_crop * norm_o + w_tag * tag_ratio + float(c_bonus))
            if tags_list
            else (norm_o + float(c_bonus))
        )

        entry = _ensure_candidate(candidates, img_id, d_path, f_name, meta_raw)
        entry["local_scores"].append(score)
        entry["match_reasons"].append(f"universal({norm_category}, raw={raw_o:.2f}, norm={norm_o:.2f}, tags={t_cnt})")
        entry["matched_detections"].append({
            "route": "universal",
            "category": norm_category,
            "detection_id": det_id,
            "bbox": db_bbox,
            "similarity": round(norm_o, 4),
            "raw_similarity": round(raw_o, 4),
            "matched_tag_count": int(t_cnt)
        })


def score_visual_candidates(con: duckdb.DuckDBPyConnection,
                            image_record: Dict[str, Any],
                            extracted_objects: List[Dict[str, Any]],
                            raw_sim_floor: float,
                            candidate_limit: int,
                            weights_cfg: Optional[Dict[str, Any]] = None) -> Dict[int, Dict[str, Any]]:
    """Runs Global Scene + all local object routes and aggregates scores per image_id using trained weights."""
    cfg = _resolve_weights_cfg(weights_cfg)
    pw = cfg["pipeline_weights"]
    th = cfg["thresholds"]

    univ_weights = pw["universal"]
    char_weights = pw["character"]
    person_weights = pw["person"]
    cm_weights = pw["cross_modal"]

    min_nature_conf = float(th.get("min_nature_confidence", MIN_NATURE_CONFIDENCE))
    strong_person_thresh = float(th.get("strong_person_arcface", 0.60))
    strong_char_thresh = float(th.get("strong_character_caformer", 0.60))

    candidates: Dict[int, Dict[str, Any]] = {}

    # Returns False when global_image is missing or < 45 px so local matches aren't diluted by a 0.0 global score
    has_global_query = _search_global_scene(
        con, candidates, image_record, raw_sim_floor, candidate_limit, univ_weights
    )

    valid_objects: List[Dict[str, Any]] = []
    for obj in extracted_objects:
        raw_cat = obj["category"].lower()
        s2_data = obj.get("stage2_result", {})

        # Ignore local detections smaller than 45 px on either side
        bbox = obj.get("bbox")
        if _is_small_bbox(bbox):
            bw, bh = _get_bbox_size(bbox)
            msg = (
                f"[visual_scorer] Ignoring small local_image detection for '{raw_cat}' "
                f"({bw:.0f}x{bh:.0f} px < {MIN_IMAGE_PX} px)."
            )
            logger.info(msg)
            print(msg)
            continue

        # Skip low-confidence 'nature' crops that often capture generic sky/foliage/terrain
        if raw_cat == "nature" and float(obj.get("confidence", 0.0)) < min_nature_conf:
            continue

        valid_objects.append(obj)

        if raw_cat == "character":
            _search_character(
                con, candidates, s2_data, raw_sim_floor, candidate_limit,
                char_weights, strong_char_thresh
            )
        elif raw_cat == "person":
            _search_person(
                con, candidates, s2_data, candidate_limit,
                person_weights, strong_person_thresh
            )
        else:
            _search_universal(
                con, candidates, obj, s2_data, raw_sim_floor, candidate_limit,
                univ_weights, min_nature_conf
            )

    if not has_global_query and not valid_objects:
        msg = (
            f"[visual_scorer] Query global_image and all local_image crops were ignored "
            f"(< {MIN_IMAGE_PX} px or invalid); returning 0 visual candidates."
        )
        logger.warning(msg)
        print(msg)
        return candidates

    has_identity_query = any(
        obj.get("category", "").lower() in ("person", "character")
        for obj in valid_objects
    )

    # Normalized global vs local crop ratio learned by RankNet
    g_w = float(univ_weights.get("global_vector_weight", 0.35))
    l_w = float(univ_weights.get("local_crop_vector_weight", 0.22))
    gl_denom = (g_w + l_w) or 1.0
    w_global_agg = g_w / gl_denom
    w_local_agg = l_w / gl_denom

    # Scale per-crop multi_crop_support bonus relative to its 0.08 prior
    mc_w = float(cm_weights.get("multi_crop_bonus", 0.08))
    per_extra_crop_bonus = 0.02 * (mc_w / 0.08)

    for entry in candidates.values():
        local_scores = entry.pop("local_scores")
        high_conf_identity = entry.pop("high_conf_identity", False)
        global_score = entry["global_score"]

        if local_scores:
            best_local = max(local_scores)
            multi_obj_bonus = min(0.10, per_extra_crop_bonus * (len(local_scores) - 1))

            if high_conf_identity:
                base = (0.75 * best_local) + (0.25 * global_score) if has_global_query else best_local
            elif has_global_query and has_identity_query:
                # Query asked for a person/character, but this candidate had NO face/character match:
                # dampen generic crop influence
                base = (0.90 * global_score) + (0.10 * best_local)
            elif has_global_query:
                base = (w_global_agg * global_score) + (w_local_agg * best_local)
            else:
                base = best_local

            raw_vis = base + multi_obj_bonus
            entry["rank_score"] = round(raw_vis, 6)
            entry["visual_score"] = round(min(1.0, raw_vis), 4)
        else:
            entry["rank_score"] = round(global_score, 6)
            entry["visual_score"] = round(global_score, 4)

        # Deduplicate matched_detections by (route, detection_id) keeping highest similarity
        dedup_dets: Dict[Any, Dict[str, Any]] = {}
        for d in entry["matched_detections"]:
            key = (d.get("route"), d.get("detection_id"))
            if key not in dedup_dets or d.get("similarity", 0.0) > dedup_dets[key].get("similarity", 0.0):
                dedup_dets[key] = d

        entry["matched_detections"] = sorted(
            dedup_dets.values(),
            key=lambda x: x.get("similarity", 0.0),
            reverse=True
        )[:5]
        entry["match_reasons"] = list(dict.fromkeys(entry["match_reasons"]))[:6]

    return candidates