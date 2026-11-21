import os
import json
import sqlite3
import logging
from typing import Dict, Any, List, Optional, Set, Tuple

import numpy as np

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

from .db_helpers import VectorIndex, extract_color_terms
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
    dims_sub = meta.get("dimensions") if isinstance(meta.get("dimensions"), dict) else {}

    for source in (data, meta, dims_sub):
        w = source.get("width") or source.get("image_width")
        h = source.get("height") or source.get("image_height")
        if w is not None and h is not None:
            try:
                return int(w), int(h)
            except (TypeError, ValueError):
                pass

    resolved_path = image_path or data.get("image_path") or data.get("source_image")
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
                      vector_index: VectorIndex,
                      image_id: int) -> Optional[Dict[str, Any]]:
    if image_id in candidates:
        return candidates[image_id]
    img_info = vector_index.images.get(image_id)
    if not img_info:
        return None
    candidates[image_id] = {
        "image_id": image_id,
        "image_path": img_info["image_path"],
        "metadata": img_info["metadata"],
        "global_score": 0.0,
        "local_scores": [],
        "match_reasons": [],
        "matched_detections": [],
        "bypass_threshold": False,
        "high_conf_identity": False
    }
    return candidates[image_id]


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """O(N) argpartition top-K selection sorted descending."""
    n = scores.size
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    if n <= k:
        return np.argsort(-scores)
    top_idx = np.argpartition(-scores, k - 1)[:k]
    return top_idx[np.argsort(-scores[top_idx])]


def _search_global_scene(vector_index: VectorIndex,
                         candidates: Dict[int, Dict[str, Any]],
                         image_record: Dict[str, Any],
                         raw_sim_floor: float,
                         candidate_limit: int,
                         univ_weights: Dict[str, float]) -> bool:
    """Matches whole-image SigLIP 2 embeddings + dominant colors via BLAS VectorIndex."""
    global_vec = image_record.get("global_vector") or []
    if not global_vec:
        return False

    q_w, q_h = _get_image_size(image_record)
    if _is_small_dimensions(q_w, q_h):
        logger.info(
            f"[visual_scorer] Ignoring query global_image ({q_w}x{q_h} px < {MIN_IMAGE_PX} px); "
            "scoring with local detections only."
        )
        return False

    raw_g_w = float(univ_weights.get("global_vector_weight", 0.35))
    raw_c_w = float(univ_weights.get("colors_weight", 0.10))
    gc_denom = (raw_g_w + raw_c_w) or 1.0
    w_glob = raw_g_w / gc_denom
    w_col = raw_c_w / gc_denom

    img_ids, valid_mask, sims = vector_index.search_global_vectors(global_vec)
    if img_ids.size == 0:
        return True

    query_colors = extract_color_terms(image_record.get("metadata"))
    color_scores_map = vector_index.compute_color_scores(query_colors) if query_colors else {}

    # Filter out small candidate images & below-floor similarities upfront
    eligible = valid_mask & (sims >= raw_sim_floor)
    elig_idx = np.nonzero(eligible)[0]
    if elig_idx.size == 0:
        return True

    elig_ids = img_ids[elig_idx]
    elig_sims = sims[elig_idx]

    if color_scores_map:
        c_arr = np.asarray([color_scores_map.get(int(i), 0.0) for i in elig_ids], dtype=np.float32)
        rank_arr = (w_glob * elig_sims) + (w_col * c_arr)
    else:
        c_arr = np.zeros_like(elig_sims)
        rank_arr = elig_sims

    top_rel = _top_k_indices(rank_arr, candidate_limit)

    for rel_i in top_rel.tolist():
        img_id = int(elig_ids[rel_i])
        raw_g = float(elig_sims[rel_i])
        c_sim = max(0.0, float(c_arr[rel_i]))

        norm_g = max(0.0, min(1.0, (raw_g - 0.45) / 0.55))
        combined = (w_glob * norm_g + w_col * c_sim) if query_colors else norm_g

        if combined >= 0.10:
            entry = _ensure_candidate(candidates, vector_index, img_id)
            if entry is not None:
                entry["global_score"] = round(combined, 4)
                entry["match_reasons"].append(
                    f"global_scene(raw={raw_g:.2f}, norm={norm_g:.2f}, color={c_sim:.2f})"
                )

    return True


def _search_character(con: sqlite3.Connection,
                      vector_index: VectorIndex,
                      candidates: Dict[int, Dict[str, Any]],
                      s2_data: Dict[str, Any],
                      raw_sim_floor: float,
                      candidate_limit: int,
                      char_weights: Dict[str, float],
                      strong_char_thresh: float) -> None:
    """Route A: Indexed Danbooru tag pre-filter + BLAS CAFormer similarity + character name bonus."""
    query_vec = s2_data.get("caformer_vector")
    if not query_vec:
        return

    caf_w = max(1e-6, float(char_weights.get("caformer_vector_weight", 0.42)))
    name_w = float(char_weights.get("named_character_bonus", 0.32))
    name_bonus_val = round(min(0.20, 0.22 * (name_w / caf_w)), 4)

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

    tag_candidate_det_ids: Optional[List[int]] = None
    name_matched_det_ids: Set[int] = set()

    if isinstance(con, sqlite3.Connection):
        if search_tags:
            ph = ", ".join(["?"] * len(search_tags))
            rows = con.execute(
                f"""
                SELECT DISTINCT d.detection_id
                FROM detections d
                JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE LOWER(d.category) = 'character'
                  AND LOWER(t.tag_name) IN ({ph})
                """,
                search_tags
            ).fetchall()
            if rows:
                tag_candidate_det_ids = [r[0] for r in rows]

        if known_names:
            n_ph = ", ".join(["?"] * len(known_names))
            n_rows = con.execute(
                f"""
                SELECT DISTINCT m.detection_id
                FROM detection_tag_mapping m
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE LOWER(t.tag_name) IN ({n_ph})
                """,
                known_names
            ).fetchall()
            name_matched_det_ids = {r[0] for r in n_rows}

    det_ids, img_ids, valid_mask, sims = vector_index.search_caformer_vectors(
        query_vec,
        candidate_det_ids=tag_candidate_det_ids
    )
    if det_ids.size == 0:
        return

    eligible = valid_mask & (sims >= char_sim_floor)
    elig_idx = np.nonzero(eligible)[0]
    if elig_idx.size == 0:
        return

    e_dets = det_ids[elig_idx]
    e_imgs = img_ids[elig_idx]
    e_sims = sims[elig_idx]

    if name_matched_det_ids:
        bonus_arr = np.asarray(
            [name_bonus_val if int(d) in name_matched_det_ids else 0.0 for d in e_dets],
            dtype=np.float32
        )
    else:
        bonus_arr = np.zeros_like(e_sims)

    rank_arr = e_sims + bonus_arr
    top_rel = _top_k_indices(rank_arr, candidate_limit)

    for rel_i in top_rel.tolist():
        det_id = int(e_dets[rel_i])
        img_id = int(e_imgs[rel_i])
        raw_sim = float(e_sims[rel_i])
        bonus = float(bonus_arr[rel_i])

        det_info = vector_index.detections.get(det_id)
        if not det_info:
            continue

        is_strong_char = raw_sim >= strong_char_thresh
        if is_strong_char:
            denom = max(0.05, 1.0 - strong_char_thresh)
            scaled = 0.78 + 0.22 * ((raw_sim - strong_char_thresh) / denom)
            score = min(1.0, scaled + bonus)
        else:
            score = min(1.0, max(0.0, raw_sim + bonus))

        entry = _ensure_candidate(candidates, vector_index, img_id)
        if entry is None:
            continue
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
            "bbox": det_info["bbox"],
            "similarity": round(raw_sim, 4),
            "high_confidence": is_strong_char
        })


def _search_person(con: sqlite3.Connection,
                   vector_index: VectorIndex,
                   candidates: Dict[int, Dict[str, Any]],
                   s2_data: Dict[str, Any],
                   candidate_limit: int,
                   person_weights: Dict[str, float],
                   strong_person_thresh: float) -> None:
    """Route B: Indexed SQLite match on verified biometric identities from PersonPipeline."""
    identity_scores: Dict[str, float] = {}
    for fm in s2_data.get("face_matches", []):
        for cand in fm.get("candidates", []):
            name_l = cand["identity"].lower()
            identity_scores[name_l] = max(identity_scores.get(name_l, 0.0), float(cand["similarity"]))

    if not identity_scores or not isinstance(con, sqlite3.Connection):
        return

    arc_w = max(1e-6, float(person_weights.get("arcface_vector_weight", 0.45)))
    named_w = float(person_weights.get("named_identity_bonus", 0.35))
    named_bonus_val = min(0.12, 0.12 * (named_w / arc_w))

    names = list(identity_scores.keys())
    ph = ", ".join(["?"] * len(names))
    rows = con.execute(
        f"""
        SELECT d.image_id, d.detection_id, LOWER(t.tag_name)
        FROM detections d
        JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
        JOIN tags t ON m.tag_id = t.tag_id
        WHERE LOWER(d.category) = 'person'
          AND LOWER(t.tag_name) IN ({ph})
        """,
        names
    ).fetchall()

    # Group matched names by detection_id
    det_identities: Dict[int, Tuple[int, Set[str]]] = {}
    for img_id, det_id, tag_l in rows:
        det_info = vector_index.detections.get(det_id)
        img_info = vector_index.images.get(img_id)
        if not det_info or not img_info or not det_info["valid_bbox"] or not img_info["valid_size"]:
            continue
        if det_id not in det_identities:
            det_identities[det_id] = (img_id, set())
        det_identities[det_id][1].add(tag_l)

    scored_dets = []
    for det_id, (img_id, matched_set) in det_identities.items():
        matched_names = sorted(matched_set)
        best_arcface = max(identity_scores.get(n, 0.0) for n in matched_names)
        scored_dets.append((best_arcface, det_id, img_id, matched_names))

    scored_dets.sort(key=lambda x: x[0], reverse=True)

    for best_arcface, det_id, img_id, matched_names in scored_dets[:candidate_limit]:
        det_info = vector_index.detections[det_id]
        is_strong_face = best_arcface >= strong_person_thresh
        has_named = any(not n.startswith("unknown_face") for n in matched_names)
        bonus = named_bonus_val if has_named else 0.0

        if is_strong_face:
            denom = max(0.05, 1.0 - strong_person_thresh)
            calibrated = min(1.0, 0.82 + 0.18 * ((best_arcface - strong_person_thresh) / denom) + bonus)
        else:
            calibrated = min(1.0, 0.50 + 0.50 * best_arcface + bonus)

        entry = _ensure_candidate(candidates, vector_index, img_id)
        if entry is None:
            continue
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
            "bbox": det_info["bbox"],
            "matched_identities": matched_names,
            "similarity": round(best_arcface, 4),
            "high_confidence": is_strong_face
        })


def _search_universal_batch(con: sqlite3.Connection,
                            vector_index: VectorIndex,
                            candidates: Dict[int, Dict[str, Any]],
                            univ_objects: List[Dict[str, Any]],
                            raw_sim_floor: float,
                            candidate_limit: int,
                            univ_weights: Dict[str, float],
                            min_nature_conf: float) -> None:
    """
    Route C (Batched): Evaluates ALL universal query crops in ONE BLAS matmul per dimension
    and ONE indexed SQLite tag lookup across all crop tags.
    """
    if not univ_objects:
        return

    raw_crop_w = float(univ_weights.get("local_crop_vector_weight", 0.22))
    raw_tag_w = float(univ_weights.get("tags_weight", 0.20))
    raw_cat_w = float(univ_weights.get("category_weight", 0.10))
    ct_denom = (raw_crop_w + raw_tag_w) or 1.0
    w_crop = raw_crop_w / ct_denom
    w_tag = raw_tag_w / ct_denom
    cat_bonus_val = round(min(0.10, 0.25 * (raw_cat_w / ct_denom)), 4)
    crop_sim_floor = max(raw_sim_floor, 0.65)

    # Group query crops by vector dimension
    by_dim: Dict[int, List[Tuple[Dict[str, Any], List[float], List[str]]]] = {}
    all_unique_tags: Set[str] = set()

    for obj in univ_objects:
        local_vec = obj.get("local_vector") or obj.get("owl_vector") or []
        if not local_vec:
            continue
        s2_data = obj.get("stage2_result", {})
        tags_list = list(dict.fromkeys(t.lower() for t in s2_data.get("tags", []) if t))
        all_unique_tags.update(tags_list)
        by_dim.setdefault(len(local_vec), []).append((obj, local_vec, tags_list))

    if not by_dim:
        return

    # ONE indexed SQLite query fetches detection_id -> matched tag_names for ALL universal tags
    det_to_tags: Dict[int, Set[str]] = {}
    if all_unique_tags and isinstance(con, sqlite3.Connection):
        tag_list_all = list(all_unique_tags)
        ph = ", ".join(["?"] * len(tag_list_all))
        for det_id, tag_l in con.execute(
            f"""
            SELECT m.detection_id, LOWER(t.tag_name)
            FROM detection_tag_mapping m
            JOIN tags t ON m.tag_id = t.tag_id
            WHERE LOWER(t.tag_name) IN ({ph})
            """,
            tag_list_all
        ):
            det_to_tags.setdefault(det_id, set()).add(tag_l)

    for dim, group in by_dim.items():
        vecs = [item[1] for item in group]
        batch_res = vector_index.search_local_vectors_batch(vecs)
        if batch_res is None:
            continue

        det_ids, img_ids, cats, confs, valid_mask, sims_2d = batch_res
        if det_ids.size == 0:
            continue

        # Base validity mask: valid bbox/image size AND not low-confidence nature
        cat_arr = np.asarray(cats, dtype=object)
        base_mask = valid_mask & ((cat_arr != "nature") | (confs >= float(min_nature_conf)))
        det_id_to_idx = {int(d): i for i, d in enumerate(det_ids.tolist())}

        for col_i, (obj, _, tags_list) in enumerate(group):
            s2_data = obj.get("stage2_result", {})
            raw_cat = obj["category"].lower()
            norm_category = s2_data.get("category", obj["category"]).lower()
            target_cats = {raw_cat, norm_category}

            crop_sims = sims_2d[:, col_i]
            tag_set = set(tags_list)
            tag_denom = float(max(1, min(len(tags_list), 5)))

            # Map detection row indices that have tag overlap for this specific crop
            tag_counts_by_row: Dict[int, int] = {}
            if tag_set and det_to_tags:
                for det_id, matched_t in det_to_tags.items():
                    row_i = det_id_to_idx.get(det_id)
                    if row_i is not None and base_mask[row_i]:
                        cnt = len(matched_t & tag_set)
                        if cnt > 0:
                            tag_counts_by_row[row_i] = cnt

            sim_mask = base_mask & (crop_sims >= crop_sim_floor)
            cand_rows = set(np.nonzero(sim_mask)[0].tolist())
            cand_rows.update(tag_counts_by_row.keys())
            if not cand_rows:
                continue

            cand_idx = np.asarray(sorted(cand_rows), dtype=np.int64)
            c_sims = crop_sims[cand_idx]
            c_tcnt = np.asarray([tag_counts_by_row.get(int(r), 0) for r in cand_idx], dtype=np.float32)
            c_t_ratio = np.minimum(c_tcnt / tag_denom, 1.0) if tags_list else np.zeros_like(c_sims)
            c_cat_b = np.asarray(
                [cat_bonus_val if cats[int(r)] in target_cats else 0.0 for r in cand_idx],
                dtype=np.float32
            )

            rank_arr = (w_crop * c_sims) + (w_tag * c_t_ratio) + c_cat_b
            top_rel = _top_k_indices(rank_arr, candidate_limit)

            for rel_i in top_rel.tolist():
                row_i = int(cand_idx[rel_i])
                det_id = int(det_ids[row_i])
                img_id = int(img_ids[row_i])
                raw_o = float(c_sims[rel_i])
                t_cnt = int(c_tcnt[rel_i])
                c_bonus = float(c_cat_b[rel_i])

                det_info = vector_index.detections.get(det_id)
                if not det_info:
                    continue

                norm_o = max(0.0, min(1.0, (raw_o - 0.55) / 0.45))
                tag_ratio = min(float(t_cnt) / tag_denom, 1.0) if tags_list else 0.0
                score = min(
                    1.0,
                    (w_crop * norm_o + w_tag * tag_ratio + c_bonus)
                    if tags_list
                    else (norm_o + c_bonus)
                )

                entry = _ensure_candidate(candidates, vector_index, img_id)
                if entry is None:
                    continue
                entry["local_scores"].append(score)
                entry["match_reasons"].append(
                    f"universal({norm_category}, raw={raw_o:.2f}, norm={norm_o:.2f}, tags={t_cnt})"
                )
                entry["matched_detections"].append({
                    "route": "universal",
                    "category": norm_category,
                    "detection_id": det_id,
                    "bbox": det_info["bbox"],
                    "similarity": round(norm_o, 4),
                    "raw_similarity": round(raw_o, 4),
                    "matched_tag_count": t_cnt
                })


def score_visual_candidates(con: Any,
                            image_record: Dict[str, Any],
                            extracted_objects: List[Dict[str, Any]],
                            raw_sim_floor: float,
                            candidate_limit: int,
                            weights_cfg: Optional[Dict[str, Any]] = None,
                            vector_index: Optional[VectorIndex] = None) -> Dict[int, Dict[str, Any]]:
    """Runs Global Scene + all local object routes and aggregates scores per image_id using trained weights."""
    if vector_index is None:
        raise ValueError("vector_index is required for optimized score_visual_candidates().")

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

    has_global_query = _search_global_scene(
        vector_index, candidates, image_record, raw_sim_floor, candidate_limit, univ_weights
    )

    valid_objects: List[Dict[str, Any]] = []
    universal_batch: List[Dict[str, Any]] = []

    for obj in extracted_objects:
        raw_cat = obj["category"].lower()
        s2_data = obj.get("stage2_result", {})

        bbox = obj.get("bbox")
        if _is_small_bbox(bbox):
            continue
        if raw_cat == "nature" and float(obj.get("confidence", 0.0)) < min_nature_conf:
            continue

        valid_objects.append(obj)

        if raw_cat == "character":
            _search_character(
                con, vector_index, candidates, s2_data, raw_sim_floor, candidate_limit,
                char_weights, strong_char_thresh
            )
        elif raw_cat == "person":
            _search_person(
                con, vector_index, candidates, s2_data, candidate_limit,
                person_weights, strong_person_thresh
            )
        else:
            universal_batch.append(obj)

    if universal_batch:
        _search_universal_batch(
            con, vector_index, candidates, universal_batch,
            raw_sim_floor, candidate_limit, univ_weights, min_nature_conf
        )

    if not has_global_query and not valid_objects:
        logger.warning(
            f"[visual_scorer] Query global_image and all local_image crops were ignored "
            f"(< {MIN_IMAGE_PX} px or invalid); returning 0 visual candidates."
        )
        return candidates

    has_identity_query = any(
        obj.get("category", "").lower() in ("person", "character")
        for obj in valid_objects
    )

    g_w = float(univ_weights.get("global_vector_weight", 0.35))
    l_w = float(univ_weights.get("local_crop_vector_weight", 0.22))
    gl_denom = (g_w + l_w) or 1.0
    w_global_agg = g_w / gl_denom
    w_local_agg = l_w / gl_denom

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