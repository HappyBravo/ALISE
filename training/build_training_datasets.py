import os
import re
import json
import random
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Any, List, Tuple, Optional


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
BUCKET_REGEX = re.compile(r"^(.+_q\d+)_\d+\.[a-zA-Z0-9]+$", re.IGNORECASE)


def index_training_images(training_dir: Path) -> Dict[str, Path]:
    """
    Recursively indexes every image under training_data/<category>/
    so filename lookups resolve to exact paths regardless of subfolder.
    """
    file_index: Dict[str, Path] = {}
    for path in training_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            # Map both exact filename and relative POSIX key (category/filename)
            file_index[path.name] = path.resolve()
            rel_key = path.relative_to(training_dir).as_posix()
            file_index[rel_key] = path.resolve()
    return file_index


def load_metadata_records(metadata_path: Path, training_dir: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Loads dataset_metadata.json and joins each entry with its verified file path on disk.
    Handles list format, wrapped dict format, and minor key variations gracefully.
    """
    with open(metadata_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        if "images" in raw and isinstance(raw["images"], list):
            raw_records = raw["images"]
        elif "data" in raw and isinstance(raw["data"], list):
            raw_records = raw["data"]
        else:
            raw_records = [{"image_filename": k, **v} for k, v in raw.items() if isinstance(v, dict)]
    else:
        raw_records = raw

    file_index = index_training_images(training_dir)
    records: List[Dict[str, Any]] = []
    missing_files: List[str] = []

    for item in raw_records:
        fname = item.get("image_filename") or item.get("image_name") or item.get("filename")
        if not fname:
            continue

        base_name = os.path.basename(fname)
        meta_cat = str(item.get("category", "")).strip().lower()

        resolved_path: Optional[Path] = None
        if meta_cat and f"{meta_cat}/{base_name}" in file_index:
            resolved_path = file_index[f"{meta_cat}/{base_name}"]
        elif fname.replace("\\", "/") in file_index:
            resolved_path = file_index[fname.replace("\\", "/")]
        elif base_name in file_index:
            resolved_path = file_index[base_name]

        if resolved_path is None or not resolved_path.exists():
            missing_files.append(fname)
            continue

        # Folder category preserves 'specific_name' even if metadata category says 'person'/'character'
        folder_cat = resolved_path.parent.name.lower()
        effective_cat = meta_cat or folder_cat

        # Extract query bucket ID (e.g., 'accessory_q00', 'specific_name_q03')
        m = BUCKET_REGEX.match(base_name)
        bucket_stem = m.group(1).lower() if m else Path(base_name).stem.lower()
        bucket_id = f"{folder_cat}::{bucket_stem}"

        raw_tags = item.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [t.strip() for t in re.split(r"[,;|]+", raw_tags) if t.strip()]
        tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()]

        desc = item.get("description") or item.get("descriptions") or ""
        if isinstance(desc, list):
            desc = " ".join(str(d).strip() for d in desc if d)
        desc = str(desc).strip()

        colors_obj = item.get("colors") or {}
        major_colors = [str(c).strip().lower() for c in colors_obj.get("major", []) if str(c).strip()]
        minor_colors = [str(c).strip().lower() for c in colors_obj.get("minor", []) if str(c).strip()]

        records.append({
            "image_filename": base_name,
            "image_path": str(resolved_path),
            "folder_category": folder_cat,
            "category": effective_cat,
            "bucket_id": bucket_id,
            "tags": tags,
            "description": desc,
            "colors": {"major": major_colors, "minor": minor_colors},
        })

    return records, missing_files


def split_buckets_stratified(
    buckets: Dict[str, List[Dict[str, Any]]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[str]]:
    """
    Splits query buckets (NOT individual images) into train / val / test
    stratified by folder_category so no bucket leaks across splits.
    """
    rng = random.Random(seed)
    by_folder: Dict[str, List[str]] = defaultdict(list)
    for b_id, items in buckets.items():
        if len(items) >= 2:
            by_folder[items[0]["folder_category"]].append(b_id)

    splits = {"train": [], "val": [], "test": []}

    for folder_cat, b_ids in sorted(by_folder.items()):
        b_ids = sorted(b_ids)
        rng.shuffle(b_ids)
        n = len(b_ids)

        if n < 3:
            splits["train"].extend(b_ids)
            continue

        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        splits["train"].extend(b_ids[:n_train])
        splits["val"].extend(b_ids[n_train:n_train + n_val])
        splits["test"].extend(b_ids[n_train + n_val:])

    return splits


def _pick_distinguishing_modifier(anchor: Dict[str, Any], target: Dict[str, Any]) -> List[str]:
    """
    Finds tags/colors present on `target` that are NOT on `anchor`
    so hybrid queries genuinely test visual identity + new text constraint.
    """
    anchor_terms = set(anchor["tags"]) | set(anchor["colors"]["major"])
    target_tags = [t for t in target["tags"] if t not in anchor_terms]
    target_colors = [c for c in target["colors"]["major"] if c not in anchor_terms]

    modifiers: List[str] = []
    if target_colors:
        modifiers.append(target_colors[0])
    if target_tags:
        modifiers.extend(target_tags[:2])

    # Fallback if anchor and target share identical tags
    if not modifiers:
        modifiers = target["colors"]["major"][:1] + target["tags"][:2]

    return modifiers[:3]


def generate_queries_for_split(
    split_name: str,
    bucket_ids: List[str],
    buckets: Dict[str, List[Dict[str, Any]]],
    all_records_by_folder: Dict[str, List[Dict[str, Any]]],
    all_records: List[Dict[str, Any]],
    anchors_per_bucket: int = 2,
    same_cat_negatives: int = 8,
    cross_cat_negatives: int = 3,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Generates image-only, text-only (description + tags/colors), and hybrid queries
    with graded relevance judgments (2 = exact target, 1 = partial match, 0 = hard negative).
    """
    rng = random.Random(seed + hash(split_name) % 10000)
    queries: List[Dict[str, Any]] = []

    for b_id in sorted(bucket_ids):
        group = sorted(buckets[b_id], key=lambda r: r["image_filename"])
        if len(group) < 2:
            continue

        folder_cat = group[0]["folder_category"]
        group_names = {r["image_filename"] for r in group}

        # Candidate pool for hard negatives (same folder/category, different bucket)
        same_cat_pool = [
            r for r in all_records_by_folder[folder_cat]
            if r["image_filename"] not in group_names
        ]
        cross_cat_pool = [
            r for r in all_records
            if r["folder_category"] != folder_cat
        ]

        def sample_negatives(prefer_terms: Optional[set] = None) -> List[Dict[str, Any]]:
            chosen: List[Dict[str, Any]] = []
            if prefer_terms and same_cat_pool:
                # Prioritize hard negatives that share text modifiers (e.g., different person, same scene/tag)
                scored = sorted(
                    same_cat_pool,
                    key=lambda r: len((set(r["tags"]) | set(r["colors"]["major"])) & prefer_terms),
                    reverse=True
                )
                top_hard = scored[:max(2, same_cat_negatives // 2)]
                rest = [r for r in same_cat_pool if r not in top_hard]
                rng.shuffle(rest)
                chosen.extend(top_hard + rest[:max(0, same_cat_negatives - len(top_hard))])
            else:
                chosen.extend(rng.sample(same_cat_pool, min(same_cat_negatives, len(same_cat_pool))))

            if cross_cat_pool:
                chosen.extend(rng.sample(cross_cat_pool, min(cross_cat_negatives, len(cross_cat_pool))))
            return chosen

        # Select 1..anchors_per_bucket anchors per bucket
        selected_anchors = group[:min(anchors_per_bucket, len(group))]

        for a_idx, anchor in enumerate(selected_anchors):
            other_positives = [r for r in group if r["image_filename"] != anchor["image_filename"]]
            negs = sample_negatives()

            # ------------------------------------------------------------------
            # 1. IMAGE-ONLY QUERY
            # ------------------------------------------------------------------
            img_judgments = {r["image_filename"]: 2 for r in other_positives}
            for n in negs:
                img_judgments[n["image_filename"]] = 0

            queries.append({
                "query_id": f"{b_id}__img_{a_idx}",
                "split": split_name,
                "mode": "image",
                "folder_category": folder_cat,
                "bucket_id": b_id,
                "query_image_path": anchor["image_path"],
                "query_image_filename": anchor["image_filename"],
                "text_query": None,
                "judgments": img_judgments,
            })

            # ------------------------------------------------------------------
            # 2A. TEXT-ONLY QUERY (Natural Description)
            # ------------------------------------------------------------------
            if anchor["description"]:
                txt_desc_judgments = {
                    anchor["image_filename"]: 2,
                    **{r["image_filename"]: 1 for r in other_positives},
                    **{n["image_filename"]: 0 for n in negs},
                }
                queries.append({
                    "query_id": f"{b_id}__txt_desc_{a_idx}",
                    "split": split_name,
                    "mode": "text",
                    "folder_category": folder_cat,
                    "bucket_id": b_id,
                    "query_image_path": None,
                    "query_image_filename": None,
                    "text_query": anchor["description"],
                    "judgments": txt_desc_judgments,
                })

            # ------------------------------------------------------------------
            # 2B. TEXT-ONLY QUERY (Compact Tags + Colors)
            # ------------------------------------------------------------------
            compact_terms = (anchor["colors"]["major"][:1] + anchor["tags"][:4])
            if compact_terms:
                term_set = set(compact_terms)
                txt_tag_judgments: Dict[str, int] = {}
                for r in group:
                    r_terms = set(r["tags"]) | set(r["colors"]["major"])
                    overlap = len(r_terms & term_set)
                    txt_tag_judgments[r["image_filename"]] = 2 if overlap >= max(1, len(term_set) // 2) else 1
                for n in sample_negatives(prefer_terms=term_set):
                    txt_tag_judgments[n["image_filename"]] = 0

                queries.append({
                    "query_id": f"{b_id}__txt_tags_{a_idx}",
                    "split": split_name,
                    "mode": "text",
                    "folder_category": folder_cat,
                    "bucket_id": b_id,
                    "query_image_path": None,
                    "query_image_filename": None,
                    "text_query": " ".join(t.replace("_", " ") for t in compact_terms),
                    "judgments": txt_tag_judgments,
                })

            # ------------------------------------------------------------------
            # 3. HYBRID QUERY (Anchor Image + Target Distinguishing Modifier)
            # ------------------------------------------------------------------
            target = other_positives[a_idx % len(other_positives)]
            modifiers = _pick_distinguishing_modifier(anchor, target)
            if modifiers:
                mod_set = set(modifiers)
                hyb_negs = sample_negatives(prefer_terms=mod_set)
                hyb_judgments: Dict[str, int] = {target["image_filename"]: 2}

                for r in other_positives:
                    if r["image_filename"] == target["image_filename"]:
                        continue
                    r_terms = set(r["tags"]) | set(r["colors"]["major"])
                    # Other images in same bucket that also match all modifiers get 2, else 1 (visual-only match)
                    hyb_judgments[r["image_filename"]] = 2 if mod_set.issubset(r_terms) else 1

                for n in hyb_negs:
                    hyb_judgments[n["image_filename"]] = 0

                # For person / character / specific_name, include realistic referential phrasing
                mod_phrase = " ".join(m.replace("_", " ") for m in modifiers)
                if folder_cat in {"person", "character", "specific_name"}:
                    hybrid_text = f"this {anchor['category']} with {mod_phrase}"
                else:
                    hybrid_text = mod_phrase

                queries.append({
                    "query_id": f"{b_id}__hyb_{a_idx}",
                    "split": split_name,
                    "mode": "hybrid",
                    "folder_category": folder_cat,
                    "bucket_id": b_id,
                    "query_image_path": anchor["image_path"],
                    "query_image_filename": anchor["image_filename"],
                    "text_query": hybrid_text,
                    "judgments": hyb_judgments,
                })

    return queries


def print_dataset_inspection(
    records: List[Dict[str, Any]],
    missing_files: List[str],
    buckets: Dict[str, List[Dict[str, Any]]],
    split_queries: Dict[str, List[Dict[str, Any]]]
) -> None:
    print("\n" + "=" * 86)
    print("ALICE TRAINING DATASET INSPECTION REPORT")
    print("=" * 86)
    print(f"Verified images matched to metadata : {len(records)}")
    print(f"Missing/unmatched metadata entries  : {len(missing_files)}")
    print(f"Total query buckets (qXX groups)    : {len(buckets)}")

    cat_counts = Counter(r["folder_category"] for r in records)
    cat_buckets = Counter(items[0]["folder_category"] for items in buckets.values())
    print("\nImages & Buckets per Category:")
    print(f"  {'Category':<18} {'Images':>8} {'Buckets':>10}")
    print("  " + "-" * 38)
    for cat in sorted(cat_counts):
        print(f"  {cat:<18} {cat_counts[cat]:>8} {cat_buckets[cat]:>10}")

    print("\nGenerated Queries by Split & Mode:")
    print(f"  {'Split':<10} {'Total':>8} {'Image':>8} {'Text':>8} {'Hybrid':>8}")
    print("  " + "-" * 46)
    for sp in ("train", "val", "test"):
        qs = split_queries[sp]
        m_cnt = Counter(q["mode"] for q in qs)
        print(f"  {sp:<10} {len(qs):>8} {m_cnt['image']:>8} {m_cnt['text']:>8} {m_cnt['hybrid']:>8}")

    print("\nSample Generated Queries (1 per mode from train):")
    shown_modes = set()
    for q in split_queries["train"]:
        if q["mode"] not in shown_modes:
            shown_modes.add(q["mode"])
            rel_counts = Counter(q["judgments"].values())
            print(f"  [{q['mode'].upper()}] id={q['query_id']}")
            print(f"     image : {q['query_image_filename']}")
            print(f"     text  : {q['text_query']}")
            print(f"     labels: rel2={rel_counts[2]}, rel1={rel_counts[1]}, rel0={rel_counts[0]}")
        if len(shown_modes) == 3:
            break
    print("=" * 86 + "\n")


def main():
    project_root = Path(__file__).resolve().parent.parent
    training_dir = project_root / "training_data"
    metadata_path = training_dir / "dataset_metadata.json"
    out_dir = project_root / "training" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    records, missing_files = load_metadata_records(metadata_path, training_dir)

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    records_by_folder: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[rec["bucket_id"]].append(rec)
        records_by_folder[rec["folder_category"]].append(rec)

    bucket_splits = split_buckets_stratified(buckets, train_ratio=0.70, val_ratio=0.15, seed=42)

    split_queries: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, b_ids in bucket_splits.items():
        qs = generate_queries_for_split(
            split_name=split_name,
            bucket_ids=b_ids,
            buckets=buckets,
            all_records_by_folder=records_by_folder,
            all_records=records,
            anchors_per_bucket=2,
            same_cat_negatives=8,
            cross_cat_negatives=3,
            seed=42,
        )
        split_queries[split_name] = qs
        with open(out_dir / f"{split_name}_queries.json", "w", encoding="utf-8") as f:
            json.dump(qs, f, indent=2)

    summary = {
        "total_verified_images": len(records),
        "missing_files_count": len(missing_files),
        "missing_files_sample": missing_files[:20],
        "categories": dict(Counter(r["folder_category"] for r in records)),
        "split_bucket_counts": {k: len(v) for k, v in bucket_splits.items()},
        "split_query_counts": {k: len(v) for k, v in split_queries.items()},
    }
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_dataset_inspection(records, missing_files, buckets, split_queries)
    print(f"Saved train/val/test query datasets to: {out_dir}")


if __name__ == "__main__":
    main()