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

logger = logging.getLogger(__name__)

MIN_NATURE_CONFIDENCE = 0.40
MIN_IMAGE_PX = 45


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
                         candidate_limit: int) -> bool:
    """Matches whole-image SigLIP 2 embeddings (1024-D / 768-D) combined with dominant color metadata.
    Returns True if global search ran, False if skipped/ignored.
    """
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
        ORDER BY (0.85 * global_sim + 0.15 * color_sim) DESC
        LIMIT ?;
    """
    rows = con.execute(sql, [global_vec] + color_params + [candidate_limit]).fetchall()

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
        combined = (0.85 * norm_g + 0.15 * c_sim) if query_colors else norm_g

        if combined >= 0.10:
            entry = _ensure_candidate(candidates, img_id, d_path, f_name, meta_raw)
            entry["global_score"] = round(combined, 4)
            entry["match_reasons"].append(f"global_scene(raw={raw_g:.2f}, norm={norm_g:.2f}, color={c_sim:.2f})")

    return True


def _search_character(con: duckdb.DuckDBPyConnection,
                      candidates: Dict[int, Dict[str, Any]],
                      s2_data: Dict[str, Any],
                      raw_sim_floor: float,
                      candidate_limit: int) -> None:
    """Route A: Coarse Danbooru tag filter + CAFormer cosine similarity + character name bonus."""
    query_vec = s2_data.get("caformer_vector")
    if not query_vec:
        return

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
                ) THEN 0.10 ELSE 0.0 END
            """
            name_params = known_names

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
        is_strong_char = raw_sim >= 0.60

        if is_strong_char:
            # High-confidence character match (>= 60%): scale 0.60..1.00 -> 0.78..1.00
            scaled = 0.78 + 0.55 * (raw_sim - 0.60)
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
                   candidate_limit: int) -> None:
    """Route B: Matches verified biometric identities from PersonPipeline.search_crop()."""
    identity_scores: Dict[str, float] = {}
    for fm in s2_data.get("face_matches", []):
        for cand in fm.get("candidates", []):
            name_l = cand["identity"].lower()
            identity_scores[name_l] = max(identity_scores.get(name_l, 0.0), float(cand["similarity"]))

    if not identity_scores:
        return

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
        is_strong_face = best_arcface >= 0.60

        if is_strong_face:
            # High-confidence biometric match (>= 60%): scale 0.60..1.00 -> 0.82..1.00
            calibrated = min(1.0, 0.82 + 0.45 * (best_arcface - 0.60))
        else:
            calibrated = min(1.0, 0.50 + 0.50 * best_arcface)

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
                      candidate_limit: int) -> None:
    """Route C: SigLIP 2 local crop vector similarity (1024-D / 768-D) + Qwen3-VL tag overlap."""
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
        f"AND (LOWER(d.category) != 'nature' OR d.confidence >= {MIN_NATURE_CONFIDENCE})"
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
            CASE WHEN LOWER(d.category) IN (?, ?) THEN 0.05 ELSE 0.0 END AS cat_bonus
        FROM sqlite_db.detections d
        JOIN sqlite_db.images i ON d.image_id = i.image_id
        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
        LEFT JOIN tag_hits th ON d.detection_id = th.detection_id
        WHERE d.local_vector IS NOT NULL
          AND d.local_vector != '[]'
          AND json_array_length(json(d.local_vector)) = {vec_dim} {nature_conf_sql}
          AND (crop_sim >= ? OR COALESCE(th.matched_tag_count, 0) > 0)
        ORDER BY (0.75 * crop_sim + 0.25 * LEAST(tag_count / {tag_denom}, 1.0) + cat_bonus) DESC
        LIMIT ?;
    """
    params = tag_params + [local_vec, raw_cat, norm_category, crop_sim_floor, candidate_limit]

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
        score = min(1.0, (0.75 * norm_o + 0.25 * tag_ratio + float(c_bonus)) if tags_list else (norm_o + float(c_bonus)))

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
                            candidate_limit: int) -> Dict[int, Dict[str, Any]]:
    """Runs Global Scene + all local object routes and aggregates scores per image_id."""
    candidates: Dict[int, Dict[str, Any]] = {}

    # Returns False when global_image is missing or < 45 px so local matches aren't diluted by a 0.0 global score
    has_global_query = _search_global_scene(
        con, candidates, image_record, raw_sim_floor, candidate_limit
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
        if raw_cat == "nature" and float(obj.get("confidence", 0.0)) < MIN_NATURE_CONFIDENCE:
            continue

        valid_objects.append(obj)

        if raw_cat == "character":
            _search_character(con, candidates, s2_data, raw_sim_floor, candidate_limit)
        elif raw_cat == "person":
            _search_person(con, candidates, s2_data, candidate_limit)
        else:
            _search_universal(con, candidates, obj, s2_data, raw_sim_floor, candidate_limit)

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

    # Aggregate final visual_score per image:
    #   - High-confidence face/character (>= 80%): 75% local identity + 25% global scene
    #   - Standard objects/scenes: 70% global scene + 30% local crop
    #   - If global_image was < 45 px (has_global_query=False): 100% local crop score
    for entry in candidates.values():
        local_scores = entry.pop("local_scores")
        high_conf_identity = entry.pop("high_conf_identity", False)
        global_score = entry["global_score"]

        if local_scores:
            best_local = max(local_scores)
            multi_obj_bonus = min(0.06, 0.02 * (len(local_scores) - 1))

            if high_conf_identity:
                base = (0.75 * best_local) + (0.25 * global_score) if has_global_query else best_local
            elif has_global_query and has_identity_query:
                # Query asked for a person/character, but this candidate had NO face/character match:
                # dampen generic clothes/background crop influence
                base = (0.85 * global_score) + (0.15 * best_local)
            elif has_global_query:
                base = (0.70 * global_score) + (0.30 * best_local)
            else:
                base = best_local

            entry["visual_score"] = round(min(1.0, base + multi_obj_bonus), 4)
        else:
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