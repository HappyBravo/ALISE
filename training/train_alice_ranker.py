import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import sys
import time
import math
import json
import sqlite3
import argparse
import inspect
import importlib
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dotenv import dotenv_values

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONFIG = dotenv_values(PROJECT_ROOT / ".env")
DB_DIR = PROJECT_ROOT / CONFIG.get("DB_DIR", "databases")
IMAGE_DB_PATH = DB_DIR / "image_pipeline.db"
FACE_DB_PATH = DB_DIR / "face_vault.db"
HF_CACHE_DIR = PROJECT_ROOT / CONFIG.get("HF_CUSTOM_CACHE", "HF_CACHE")
CATEGORY_MAP_PATH = PROJECT_ROOT / "category_mappings.json"
WEIGHTS_OUT_PATH = PROJECT_ROOT / "configs" / "scoring_weights.json"

from pipeline.embedding.image_embedder import ImageEmbedder
from pipeline.stage_2.universal.stage2_universal import UniversalPipeline


FEATURE_KEYS = [
    # Vectors
    "global_vec_sim",
    "local_crop_vec_sim",
    "person_arcface_sim",
    "character_caformer_sim",
    "text_vec_sim",
    # Named Identities
    "person_named_match",
    "character_named_match",
    # Metadata
    "category_match",
    "tags_match",
    "description_match",
    "colors_match",
    # Interactions
    "multi_crop_support",
    "dual_modality_hit",
    "identity_plus_context",
]

PRIOR_WEIGHTS = [
    0.35,  # global_vec_sim
    0.22,  # local_crop_vec_sim
    0.45,  # person_arcface_sim
    0.42,  # character_caformer_sim
    0.30,  # text_vec_sim
    0.35,  # person_named_match
    0.32,  # character_named_match
    0.10,  # category_match
    0.20,  # tags_match
    0.18,  # description_match
    0.10,  # colors_match
    0.08,  # multi_crop_support
    0.16,  # dual_modality_hit
    0.25,  # identity_plus_context
]


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs}h {mins:02d}m {secs:02d}s" if hrs > 0 else f"{mins:02d}m {secs:02d}s"


def _atomic_write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _decode_vec(blob: Any) -> Optional[np.ndarray]:
    if blob is None:
        return None
    if isinstance(blob, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(blob, dtype=np.float32).copy()
    elif isinstance(blob, str):
        arr = np.asarray(json.loads(blob), dtype=np.float32)
    else:
        arr = np.asarray(blob, dtype=np.float32)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-8 else None


def _cos_sim(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> float:
    if v1 is None or v2 is None or v1.shape != v2.shape:
        return 0.0
    return float(np.dot(v1, v2))


# ==============================================================================
# STEP A: FAST IN-MEMORY DB SNAPSHOT + BATCH TEXT ENCODING
# ==============================================================================
def load_ingested_db_snapshot(db_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Loads all pre-ingested images, vectors, detections, tags, descriptions,
    and colors from SQLite into RAM in < 1 second so feature extraction
    never re-runs OWLv2, SAHI, or Qwen3-VL vision on query images.
    """
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    # 1. Load images
    img_rows = conn.execute(
        "SELECT image_id, file_name, global_vector, metadata FROM images WHERE is_processed = 1;"
    ).fetchall()

    by_id: Dict[int, Dict[str, Any]] = {}
    by_fname: Dict[str, Dict[str, Any]] = {}

    for r in img_rows:
        meta = json.loads(r["metadata"]) if r["metadata"] else {}
        colors_raw = meta.get("colors") if isinstance(meta.get("colors"), dict) else meta
        colors: Set[str] = set()
        for k in ("major", "second", "minor"):
            vals = colors_raw.get(k, []) if isinstance(colors_raw, dict) else []
            if isinstance(vals, list):
                colors.update(str(c).strip().lower() for c in vals if c)
            elif isinstance(vals, str) and vals.strip():
                colors.add(vals.strip().lower())

        rec = {
            "image_id": r["image_id"],
            "file_name": r["file_name"],
            "global_vec": _decode_vec(r["global_vector"]),
            "colors": colors,
            "image_tags": set(),
            "detections": [],
        }
        by_id[r["image_id"]] = rec
        by_fname[r["file_name"]] = rec

    # 2. Load image-level tags if table exists
    try:
        for r in conn.execute("""
            SELECT m.image_id, LOWER(t.tag_name) AS tag_name
            FROM image_tag_mapping m
            JOIN tags t ON m.tag_id = t.tag_id;
        """).fetchall():
            if r["image_id"] in by_id:
                by_id[r["image_id"]]["image_tags"].add(r["tag_name"])
    except sqlite3.OperationalError:
        pass

    # 3. Load detections + vectors
    det_rows = conn.execute("""
        SELECT detection_id, image_id, LOWER(COALESCE(category, '')) AS category,
               COALESCE(description, '') AS description, local_vector, caformer_vector
        FROM detections;
    """).fetchall()

    det_by_id: Dict[int, Dict[str, Any]] = {}
    for r in det_rows:
        img_rec = by_id.get(r["image_id"])
        if img_rec is None:
            continue
        det = {
            "detection_id": r["detection_id"],
            "category": r["category"],
            "description": r["description"].lower(),
            "local_vec": _decode_vec(r["local_vector"]),
            "caformer_vec": _decode_vec(r["caformer_vector"]),
            "tags": set(),
            "person_ids": set(),
            "char_names": set(),
        }
        img_rec["detections"].append(det)
        det_by_id[r["detection_id"]] = det

    # 4. Load detection tags & named identities
    for r in conn.execute("""
        SELECT m.detection_id, LOWER(t.tag_name) AS tag_name, LOWER(COALESCE(t.tag_type, '')) AS tag_type
        FROM detection_tag_mapping m
        JOIN tags t ON m.tag_id = t.tag_id;
    """).fetchall():
        det = det_by_id.get(r["detection_id"])
        if det is None:
            continue
        tname = r["tag_name"]
        ttype = r["tag_type"]
        det["tags"].add(tname)
        if ttype == "person_identity" or tname.startswith("unknown_face"):
            det["person_ids"].add(tname)
        elif ttype == "character" or det["category"] == "character":
            det["char_names"].add(tname)

    conn.close()
    print(
        f"[Step 2/4] Loaded {len(by_fname)} pre-ingested images & {len(det_by_id)} detections "
        f"into RAM in {_fmt_duration(time.perf_counter() - t0)}.",
        flush=True,
    )
    return by_fname


def _find_universal_pipeline_cls():
    """Finds UniversalPipeline (or any class with expand_text_query) under pipeline/."""
    for py_file in sorted((PROJECT_ROOT / "pipeline").rglob("*.py")):
        if py_file.name.startswith("__"):
            continue
        mod_name = ".".join(py_file.relative_to(PROJECT_ROOT).with_suffix("").parts)
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if obj.__module__ == mod.__name__ and (name == "UniversalPipeline" or hasattr(obj, "expand_text_query")):
                return obj
    raise ImportError("Could not find UniversalPipeline with 'expand_text_query' under pipeline/")


def _instantiate_matching_kwargs(cls, candidate_kwargs: Dict[str, Any]):
    """Passes only the keyword arguments accepted by `cls.__init__`."""
    valid_params = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}
    filtered = {k: v for k, v in candidate_kwargs.items() if k in valid_params and v is not None}
    return cls(**filtered)


def encode_unique_text_queries(
    unique_texts: List[str],
    cache_path: Path
) -> Dict[str, Dict[str, Any]]:
    """
    Encodes all unique text queries with ALICE's ImageEmbedder (SigLIP 2)
    and expands tags/categories/colors using Qwen3-VL in text-only mode.
    """
    text_cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            text_cache = json.load(f)

    missing = [t for t in unique_texts if t and t not in text_cache]
    if not missing:
        print(f"[Step 3/4] All {len(unique_texts)} unique text queries already encoded in cache.", flush=True)
        return text_cache

    print(f"[Step 3/4] Encoding {len(missing)} unique text queries (SigLIP 2 + Qwen3-VL text-only)...", flush=True)
    from dotenv import dotenv_values
    config = dotenv_values(PROJECT_ROOT / ".env")
    hf_cache = str(PROJECT_ROOT / config.get("HF_CUSTOM_CACHE", "HF_CACHE"))
    embed_tier = config.get("EMBEDDER_TIER", "large")

    # 1. Encode all text embeddings with pipeline.embedding.image_embedder.ImageEmbedder
    t_sig = time.perf_counter()
    embedder = ImageEmbedder(
        model_id=embed_tier,
        hf_cache_dir=hf_cache,
        device="cuda",
        use_fp16=True,
        auto_fallback_to_base=False,
    )

    siglip_vecs: Dict[str, List[float]] = {}
    pbar_sig = (
        tqdm(total=len(missing), desc="SigLIP 2 Text Embed", unit="txt", miniters=1, file=sys.stdout)
        if HAS_TQDM
        else None
    )
    for txt in missing:
        siglip_vecs[txt] = embedder.embed_text(txt)
        if pbar_sig:
            pbar_sig.update(1)
    if pbar_sig:
        pbar_sig.close()

    embedder.release_vram()
    del embedder
    print(f"  -> SigLIP 2 text embeddings ready in {_fmt_duration(time.perf_counter() - t_sig)}.", flush=True)

    # 2. Expand structured tags/categories/colors with Qwen3-VL in text-only mode
    t_qwen = time.perf_counter()
    with open(CATEGORY_MAP_PATH, "r", encoding="utf-8") as f:
        category_mapping = json.load(f)
    valid_cats = list(category_mapping.keys())

    univ = UniversalPipeline(
        hf_cache_dir=str(HF_CACHE_DIR),
        db_path=str(IMAGE_DB_PATH),
        device="cuda" if torch.cuda.is_available() else "cpu",
        context_size=2048,
        max_output_tokens=256,
        temperature=0.1,
        load_vision=False,
    )

    pbar_q = (
        tqdm(total=len(missing), desc="Qwen3-VL Text Expand", unit="txt", miniters=1, file=sys.stdout)
        if HAS_TQDM
        else None
    )

    for idx, txt in enumerate(missing, start=1):
        exp = univ.expand_text_query(
            text_query=txt,
            valid_categories=valid_cats,
            verbose=False,
        )

        text_cache[txt] = {
            "vec": siglip_vecs[txt],
            "categories": [c.lower() for c in exp.get("categories", [])],
            "tags": [t.lower() for t in exp.get("tags", [])],
            "colors": [c.lower() for c in exp.get("colors", [])],
            "keywords": [k.lower() for k in exp.get("keywords", [])],
        }
        if idx % 25 == 0 or idx == len(missing):
            _atomic_write_json(text_cache, cache_path)
        if pbar_q:
            pbar_q.update(1)
    if pbar_q:
        pbar_q.close()

    if hasattr(univ, "release_vram"):
        univ.release_vram()
    elif hasattr(univ, "unload_model"):
        univ.unload_model()
    del univ

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"  -> Qwen3-VL text expansions ready in {_fmt_duration(time.perf_counter() - t_qwen)}.", flush=True)
    
    return text_cache


def compute_pair_features(
    q: Dict[str, Any],
    cand: Dict[str, Any],
    db_snap: Dict[str, Dict[str, Any]],
    text_cache: Dict[str, Dict[str, Any]]
) -> Dict[str, float]:
    """
    Computes the exact 14 normalized ALICE features between query `q`
    and pre-ingested candidate image `cand` in microseconds.
    """
    q_img = db_snap.get(q["query_image_filename"]) if q.get("query_image_filename") else None
    t_info = text_cache.get(q["text_query"]) if q.get("text_query") else None

    # 1. Global visual similarity (calibrated [0.45, 1.0] -> [0, 1])
    global_vec_sim = 0.0
    if q_img is not None:
        raw_g = _cos_sim(q_img["global_vec"], cand["global_vec"])
        global_vec_sim = max(0.0, min(1.0, (raw_g - 0.45) / 0.55))

    # 2. Local crop, ArcFace person, CAFormer character & named matches
    local_crop_vec_sim = 0.0
    person_arcface_sim = 0.0
    character_caformer_sim = 0.0
    person_named_match = 0.0
    character_named_match = 0.0
    matched_crop_count = 0

    if q_img is not None:
        q_person_named = {
            pid for d in q_img["detections"] for pid in d["person_ids"]
            if not pid.startswith("unknown_face")
        }
        q_char_named = {
            cid for d in q_img["detections"] for cid in d["char_names"]
            if not cid.startswith("unknown_character")
        }

        for c_det in cand["detections"]:
            if q_person_named and (q_person_named & c_det["person_ids"]):
                person_named_match = 1.0
            if q_char_named and (q_char_named & c_det["char_names"]):
                character_named_match = 1.0

            best_det_sim = 0.0
            for q_det in q_img["detections"]:
                if q_det["category"] == "person" and c_det["category"] == "person":
                    if q_det["person_ids"] & c_det["person_ids"]:
                        person_arcface_sim = max(person_arcface_sim, 0.92)
                        best_det_sim = max(best_det_sim, 0.92)
                    else:
                        raw_p = _cos_sim(q_det["local_vec"], c_det["local_vec"])
                        cal_p = max(0.0, min(1.0, (raw_p - 0.55) / 0.45))
                        person_arcface_sim = max(person_arcface_sim, cal_p * 0.75)
                        best_det_sim = max(best_det_sim, cal_p * 0.75)
                elif q_det["category"] == "character" and c_det["category"] == "character":
                    raw_c = _cos_sim(q_det["caformer_vec"], c_det["caformer_vec"])
                    if raw_c >= 0.60:
                        cal_c = min(1.0, 0.78 + 0.22 * ((raw_c - 0.60) / 0.40))
                        character_caformer_sim = max(character_caformer_sim, cal_c)
                        best_det_sim = max(best_det_sim, cal_c)
                else:
                    raw_u = _cos_sim(q_det["local_vec"], c_det["local_vec"])
                    cal_u = max(0.0, min(1.0, (raw_u - 0.55) / 0.45))
                    local_crop_vec_sim = max(local_crop_vec_sim, cal_u)
                    best_det_sim = max(best_det_sim, cal_u)

            if best_det_sim >= 0.45:
                matched_crop_count += 1

    # 3. Text embedding similarity (calibrated [0.04, 0.16] -> [0, 1])
    text_vec_sim = 0.0
    if t_info is not None and t_info.get("vec"):
        t_vec = np.asarray(t_info["vec"], dtype=np.float32)
        raw_tv = _cos_sim(t_vec, cand["global_vec"])
        for c_det in cand["detections"]:
            raw_tv = max(raw_tv, _cos_sim(t_vec, c_det["local_vec"]))
        text_vec_sim = max(0.0, min(1.0, (raw_tv - 0.04) / 0.12))

    # 4. Metadata overlaps (category, tags, description, colors)
    q_cats: Set[str] = set()
    q_tags: Set[str] = set()
    q_colors: Set[str] = set()
    q_keywords: Set[str] = set()

    if q_img is not None:
        q_cats.update(d["category"] for d in q_img["detections"] if d["category"])
        q_tags.update(q_img["image_tags"])
        for d in q_img["detections"]:
            q_tags.update(d["tags"])
        q_colors.update(q_img["colors"])

    if t_info is not None:
        q_cats.update(t_info["categories"])
        q_tags.update(t_info["tags"])
        q_colors.update(t_info["colors"])
        q_keywords.update(t_info["keywords"])
        q_tokens = set(re.split(r"[\s_\-,]+", q["text_query"].lower()))
        for c_det in cand["detections"]:
            for pid in c_det["person_ids"]:
                if not pid.startswith("unknown_face") and (pid in q_tokens or pid.replace("_", " ") in q["text_query"].lower()):
                    person_named_match = 1.0
            for cid in c_det["char_names"]:
                if not cid.startswith("unknown_character") and (cid in q_tokens or cid.replace("_", " ") in q["text_query"].lower()):
                    character_named_match = 1.0

    cand_cats = {d["category"] for d in cand["detections"] if d["category"]}
    cand_tags = set(cand["image_tags"])
    cand_desc = " ".join(d["description"] for d in cand["detections"])
    for d in cand["detections"]:
        cand_tags.update(d["tags"])

    category_match = 1.0 if (q_cats and (q_cats & cand_cats)) else 0.0
    tags_match = (len(q_tags & cand_tags) / max(1, min(len(q_tags), 5))) if q_tags else 0.0
    tags_match = min(1.0, tags_match)

    if q_keywords:
        kw_hits = sum(1 for kw in q_keywords if kw in cand_desc or kw.replace(" ", "_") in cand_tags)
        description_match = min(1.0, kw_hits / len(q_keywords))
    elif t_info is not None and q.get("text_query"):
        words = [w for w in re.split(r"\W+", q["text_query"].lower()) if len(w) > 3]
        description_match = min(1.0, sum(1 for w in words if w in cand_desc) / max(1, min(len(words), 6)))
    else:
        description_match = 0.0

    colors_match = min(1.0, len(q_colors & cand["colors"]) / max(1, len(q_colors))) if q_colors else 0.0

    # 5. Interaction signals
    multi_crop_support = min(1.0, max(0, matched_crop_count - 1) / 3.0)
    vis_active = max(global_vec_sim, local_crop_vec_sim, person_arcface_sim, character_caformer_sim) > 0.25
    txt_active = max(text_vec_sim, tags_match, description_match) > 0.25
    dual_modality_hit = 1.0 if (q["mode"] == "hybrid" and vis_active and txt_active) else 0.0

    id_strength = max(person_named_match, character_named_match, person_arcface_sim, character_caformer_sim)
    identity_plus_context = id_strength * min(1.0, tags_match + description_match)

    return {
        "global_vec_sim": round(global_vec_sim, 4),
        "local_crop_vec_sim": round(local_crop_vec_sim, 4),
        "person_arcface_sim": round(person_arcface_sim, 4),
        "character_caformer_sim": round(character_caformer_sim, 4),
        "text_vec_sim": round(text_vec_sim, 4),
        "person_named_match": round(person_named_match, 4),
        "character_named_match": round(character_named_match, 4),
        "category_match": round(category_match, 4),
        "tags_match": round(tags_match, 4),
        "description_match": round(description_match, 4),
        "colors_match": round(colors_match, 4),
        "multi_crop_support": round(multi_crop_support, 4),
        "dual_modality_hit": round(dual_modality_hit, 4),
        "identity_plus_context": round(identity_plus_context, 4),
    }


def build_fast_feature_cache(
    queries_by_split: Dict[str, List[Dict[str, Any]]],
    art_dir: Path
) -> Dict[str, List[Dict[str, Any]]]:
    cache_path = art_dir / "feature_cache.json"
    text_cache_path = art_dir / "text_encoding_cache.json"

    from dotenv import dotenv_values
    config = dotenv_values(PROJECT_ROOT / ".env")
    db_path = os.path.join(config.get("DB_DIR", "databases"), "image_pipeline.db")

    db_snap = load_ingested_db_snapshot(db_path)

    unique_texts = sorted({
        q["text_query"]
        for qs in queries_by_split.values()
        for q in qs
        if q.get("text_query")
    })
    text_cache = encode_unique_text_queries(unique_texts, text_cache_path)

    t0 = time.perf_counter()
    feature_data: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    total_q = sum(len(v) for v in queries_by_split.values())
    pbar = tqdm(total=total_q, desc="Building Pair Features", unit="query", miniters=1, file=sys.stdout) if HAS_TQDM else None

    for sp in ("train", "val", "test"):
        for q in queries_by_split[sp]:
            for cand_fname, rel in q["judgments"].items():
                cand = db_snap.get(cand_fname)
                feats = (
                    compute_pair_features(q, cand, db_snap, text_cache)
                    if cand is not None
                    else {k: 0.0 for k in FEATURE_KEYS}
                )
                feature_data[sp].append({
                    "query_id": q["query_id"],
                    "mode": q["mode"],
                    "folder_category": q["folder_category"],
                    "candidate_filename": cand_fname,
                    "relevance": int(rel),
                    "features": feats,
                })
            if pbar:
                pbar.update(1)
    if pbar:
        pbar.close()

    _atomic_write_json(feature_data, cache_path)
    print(f"Saved full feature cache ({total_q} queries) in {_fmt_duration(time.perf_counter() - t0)} -> {cache_path}", flush=True)
    return feature_data


# ==============================================================================
# STEP B: RANKNET MODEL + EVALUATION METRICS (NDCG@10, MRR, PAIRWISE ACC)
# ==============================================================================
class ALICERankNet(nn.Module):
    def __init__(self, prior_weights: List[float]):
        super().__init__()
        priors = torch.tensor(prior_weights, dtype=torch.float32)
        init_raw = torch.log(torch.expm1(torch.clamp(priors, min=1e-3)))
        self.raw_weights = nn.Parameter(init_raw)
        self.register_buffer("prior_weights", priors)

    def weights(self) -> torch.Tensor:
        return F.softplus(self.raw_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weights())


def build_pairwise_tensors(rows: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r["query_id"], []).append(r)

    pos_list, neg_list = [], []
    for q_rows in by_q.values():
        for i in range(len(q_rows)):
            for j in range(len(q_rows)):
                if q_rows[i]["relevance"] > q_rows[j]["relevance"]:
                    pos_list.append([float(q_rows[i]["features"].get(k, 0.0)) for k in FEATURE_KEYS])
                    neg_list.append([float(q_rows[j]["features"].get(k, 0.0)) for k in FEATURE_KEYS])

    if not pos_list:
        raise ValueError("No valid (pos, neg) pairs found in split.")

    return torch.tensor(pos_list, dtype=torch.float32), torch.tensor(neg_list, dtype=torch.float32)


def compute_ranking_metrics(
    rows: List[Dict[str, Any]],
    weights_vec: torch.Tensor,
    k: int = 10
) -> Dict[str, float]:
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r["query_id"], []).append(r)

    ndcgs, mrrs = [], []
    correct_pairs, total_pairs = 0, 0
    w_list = weights_vec.detach().tolist()

    for q_rows in by_q.values():
        scored = []
        for r in q_rows:
            s = sum(w_list[i] * float(r["features"].get(FEATURE_KEYS[i], 0.0)) for i in range(len(FEATURE_KEYS)))
            scored.append((s, int(r["relevance"])))

        for i in range(len(scored)):
            for j in range(len(scored)):
                if scored[i][1] > scored[j][1]:
                    total_pairs += 1
                    if scored[i][0] > scored[j][0]:
                        correct_pairs += 1

        ranked = sorted(scored, key=lambda x: x[0], reverse=True)
        ideal = sorted([rel for _, rel in scored], reverse=True)

        dcg = sum(((2 ** rel) - 1) / math.log2(rank + 2) for rank, (_, rel) in enumerate(ranked[:k]))
        idcg = sum(((2 ** rel) - 1) / math.log2(rank + 2) for rank, rel in enumerate(ideal[:k]))
        if idcg > 0:
            ndcgs.append(dcg / idcg)

        top_rel = max(ideal) if ideal else 0
        rr = 0.0
        for rank, (_, rel) in enumerate(ranked, start=1):
            if rel == top_rel and rel > 0:
                rr = 1.0 / rank
                break
        if top_rel > 0:
            mrrs.append(rr)

    return {
        f"ndcg@{k}": round(sum(ndcgs) / max(1, len(ndcgs)), 4),
        "mrr": round(sum(mrrs) / max(1, len(mrrs)), 4),
        "pair_acc": round(correct_pairs / max(1, total_pairs), 4),
        "num_queries": len(by_q),
    }


def save_training_plots(
    history: List[Dict[str, Any]],
    prior_weights: List[float],
    learned_weights: List[float],
    plot_dir: Path
) -> None:
    if not HAS_MATPLOTLIB:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_title("Pairwise Ranking Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_pair_acc"] for h in history], label="Val Pairwise Acc", color="tab:green")
    axes[1].set_title("Validation Pairwise Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["val_ndcg@10"] for h in history], label="Val NDCG@10", color="tab:orange")
    axes[2].plot(epochs, [h["val_mrr"] for h in history], label="Val MRR", color="tab:purple")
    axes[2].set_title("Validation Ranking Quality")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_dir / "training_curves.png", dpi=140)
    plt.close()

    y_pos = list(range(len(FEATURE_KEYS)))
    bar_h = 0.38
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh([y - bar_h / 2 for y in y_pos], prior_weights, height=bar_h, label="Prior Weight", alpha=0.65)
    ax.barh([y + bar_h / 2 for y in y_pos], learned_weights, height=bar_h, label="Trained Weight", alpha=0.90)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(FEATURE_KEYS)
    ax.invert_yaxis()
    ax.set_xlabel("Weight Value")
    ax.set_title("ALICE RankNet: Prior vs. Learned Signal Weights")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_dir / "weight_comparison.png", dpi=140)
    plt.close()
    print(f"Saved inspection plots -> {plot_dir}", flush=True)


def export_scoring_weights(
    learned_vec: torch.Tensor,
    trained_pairs: int,
    test_metrics: Dict[str, Any],
    output_path: Path
) -> None:
    learned = dict(zip(FEATURE_KEYS, [round(v, 4) for v in learned_vec.detach().tolist()]))

    artifact = {
        "version": "2.0.0",
        "trained_pairs": trained_pairs,
        "test_metrics": test_metrics,
        "feature_weights": learned,
        "pipeline_weights": {
            "person": {
                "arcface_vector_weight": learned["person_arcface_sim"],
                "named_identity_bonus": learned["person_named_match"],
                "context_interaction_bonus": learned["identity_plus_context"],
            },
            "character": {
                "caformer_vector_weight": learned["character_caformer_sim"],
                "named_character_bonus": learned["character_named_match"],
                "context_interaction_bonus": learned["identity_plus_context"],
            },
            "universal": {
                "global_vector_weight": learned["global_vec_sim"],
                "local_crop_vector_weight": learned["local_crop_vec_sim"],
                "category_weight": learned["category_match"],
                "tags_weight": learned["tags_match"],
                "description_weight": learned["description_match"],
                "colors_weight": learned["colors_match"],
            },
            "cross_modal": {
                "text_vector_weight": learned["text_vec_sim"],
                "multi_crop_bonus": learned["multi_crop_support"],
                "dual_modality_bonus": learned["dual_modality_hit"],
            },
        },
        "thresholds": {
            "strong_person_arcface": 0.60,
            "strong_character_caformer": 0.60,
            "min_nature_confidence": 0.40,
            "min_crop_px": 48,
        },
    }

    _atomic_write_json(artifact, output_path)
    print(f"Atomically exported trained weights -> {output_path}", flush=True)


def train_and_inspect(
    feature_data: Dict[str, List[Dict[str, Any]]],
    epochs: int = 400,
    lr: float = 0.02,
    l2_anchor: float = 0.04,
    log_every: int = 20
) -> None:
    train_rows = feature_data["train"]
    val_rows = feature_data["val"]
    test_rows = feature_data["test"]

    x_tr_pos, x_tr_neg = build_pairwise_tensors(train_rows)
    x_va_pos, x_va_neg = build_pairwise_tensors(val_rows)

    model = ALICERankNet(prior_weights=PRIOR_WEIGHTS)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_ndcg = -1.0
    best_weights = model.weights().detach().clone()
    history: List[Dict[str, Any]] = []

    print("\n" + "=" * 86, flush=True)
    print(f"[Step 4/4] TRAINING ALICERankNet | Train Pairs: {len(x_tr_pos)} | Val Pairs: {len(x_va_pos)}", flush=True)
    print("=" * 86, flush=True)
    print(f"{'Epoch':>6} | {'TrainLoss':>9} | {'ValLoss':>9} | {'ValPairAcc':>10} | {'ValNDCG@10':>10} | {'ValMRR':>8}", flush=True)
    print("-" * 68, flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        tr_diff = model(x_tr_pos) - model(x_tr_neg)
        tr_rank_loss = F.softplus(-tr_diff).mean()
        reg_loss = l2_anchor * torch.mean((model.weights() - model.prior_weights) ** 2)
        loss = tr_rank_loss + reg_loss
        loss.backward()
        optimizer.step()

        if ep == 1 or ep % log_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                va_diff = model(x_va_pos) - model(x_va_neg)
                va_loss = float(F.softplus(-va_diff).mean().item())
                w_now = model.weights().detach()
                val_metrics = compute_ranking_metrics(val_rows, w_now, k=10)

            record = {
                "epoch": ep,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(va_loss, 4),
                "val_pair_acc": val_metrics["pair_acc"],
                "val_ndcg@10": val_metrics["ndcg@10"],
                "val_mrr": val_metrics["mrr"],
            }
            history.append(record)

            marker = ""
            if val_metrics["ndcg@10"] >= best_val_ndcg:
                best_val_ndcg = val_metrics["ndcg@10"]
                best_weights = w_now.clone()
                marker = " *"

            print(
                f"{ep:>6} | {record['train_loss']:>9.4f} | {record['val_loss']:>9.4f} | "
                f"{record['val_pair_acc']:>10.4f} | {record['val_ndcg@10']:>10.4f} | "
                f"{record['val_mrr']:>8.4f}{marker}",
                flush=True,
            )

    prior_vec = torch.tensor(PRIOR_WEIGHTS, dtype=torch.float32)
    print("\n" + "=" * 86, flush=True)
    print("HELD-OUT TEST SPLIT EVALUATION (BASELINE PRIORS vs. TRAINED WEIGHTS)", flush=True)
    print("=" * 86, flush=True)
    print(f"{'Subset':<12} | {'Base NDCG@10':>12} {'New NDCG@10':>12} | {'Base MRR':>9} {'New MRR':>9} | {'New PairAcc':>11}", flush=True)
    print("-" * 80, flush=True)

    test_report: Dict[str, Any] = {}
    for subset in ("overall", "image", "text", "hybrid"):
        sub_rows = test_rows if subset == "overall" else [r for r in test_rows if r["mode"] == subset]
        if not sub_rows:
            continue
        base_m = compute_ranking_metrics(sub_rows, prior_vec, k=10)
        new_m = compute_ranking_metrics(sub_rows, best_weights, k=10)
        test_report[subset] = {"baseline": base_m, "trained": new_m}
        print(
            f"{subset:<12} | {base_m['ndcg@10']:>12.4f} {new_m['ndcg@10']:>12.4f} | "
            f"{base_m['mrr']:>9.4f} {new_m['mrr']:>9.4f} | {new_m['pair_acc']:>11.4f}",
            flush=True,
        )

    print("\n" + "=" * 86, flush=True)
    print("LEARNED SIGNAL WEIGHTS INSPECTION", flush=True)
    print("=" * 86, flush=True)
    print(f"  {'Feature Key':<26} {'Prior':>10} {'Learned':>10} {'Delta':>10}", flush=True)
    print("  " + "-" * 60, flush=True)
    learned_list = best_weights.tolist()
    for k_name, p_val, l_val in zip(FEATURE_KEYS, PRIOR_WEIGHTS, learned_list):
        delta = l_val - p_val
        print(f"  {k_name:<26} {p_val:>10.4f} {l_val:>10.4f} {delta:>+10.4f}", flush=True)

    art_dir = PROJECT_ROOT / "training" / "artifacts"
    _atomic_write_json({"history": history, "test_report": test_report}, art_dir / "training_history.json")
    save_training_plots(history, PRIOR_WEIGHTS, learned_list, art_dir / "plots")
    export_scoring_weights(
        learned_vec=best_weights,
        trained_pairs=int(len(x_tr_pos)),
        test_metrics=test_report,
        output_path=PROJECT_ROOT / "configs" / "scoring_weights.json",
    )


def main():
    parser = argparse.ArgumentParser(description="Fast ALICE RankNet feature extraction and weight training.")
    parser.add_argument("--use-cached-features", action="store_true")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--l2-anchor", type=float, default=0.04)
    args = parser.parse_args()

    print("[Step 1/4] Loading train / val / test query splits...", flush=True)
    art_dir = PROJECT_ROOT / "training" / "artifacts"
    cache_path = art_dir / "feature_cache.json"

    queries_by_split = {}
    for sp in ("train", "val", "test"):
        q_path = art_dir / f"{sp}_queries.json"
        if not q_path.exists():
            raise FileNotFoundError(f"Missing {q_path}. Run training/build_training_datasets.py first.")
        with open(q_path, "r", encoding="utf-8") as f:
            queries_by_split[sp] = json.load(f)

    if args.use_cached_features and cache_path.exists():
        print(f"[Step 2/4] Loading cached features directly from {cache_path}...", flush=True)
        with open(cache_path, "r", encoding="utf-8") as f:
            feature_data = json.load(f)
    else:
        feature_data = build_fast_feature_cache(queries_by_split, art_dir=art_dir)

    train_and_inspect(
        feature_data=feature_data,
        epochs=args.epochs,
        lr=args.lr,
        l2_anchor=args.l2_anchor,
    )


if __name__ == "__main__":
    main()