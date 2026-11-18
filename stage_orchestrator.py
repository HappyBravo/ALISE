import os
import gc
import json
import shutil
import tempfile
import logging
from typing import Dict, Any, List, Optional

import torch
import duckdb
from dotenv import dotenv_values

from pipeline.stage_1.stage1_inference import OWLv2Pipeline
from pipeline.stage_2.person.stage2_person import PersonPipeline
from pipeline.stage_2.character.stage2_character import CharacterPipeline
from pipeline.stage_2.universal.stage2_universal import UniversalPipeline

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ALICE_Orchestrator:
    """
    Unified Stage 1 & Stage 2 Orchestrator for the ALICE Project.
    Supports:
      1. Ingestion Mode: Full Stage 1 -> Stage 2 tagging and SQLite persistence.
      2. Search Mode: Zero-write in-memory extraction + DuckDB Filter & Rank search.
      3. HITL Identity Management: Passthrough utility for renaming face identities.
    """

    def __init__(self,
                 db_path: str,
                 face_db_path: str,
                 face_encryption_key: str,
                 category_mapping: Dict[str, str],
                 hf_cache_dir: Optional[str] = '',
                 face_crop_dir: Optional[str] = '',
                 device: Optional[str] = 'cuda',
                 visualize: Optional[bool] = False,
                 mode: Optional[str] = 'search' # 'store'
                ):
        self.mode = mode.strip().lower()

        # In search mode, we aggressively force all DB paths to None to bypass SQLite writes
        if self.mode in ['store', 'ingest']:
            logger.info("Initializing Orchestrator in STORE mode. Database writes enabled.")
            self.db_path = db_path
            self.face_db_path = face_db_path
            self.face_encryption_key = face_encryption_key
        else : 
            # search mode
            logger.info("Initializing Orchestrator in SEARCH mode. Database writes disabled.")
            self.db_path = None
            self.face_db_path = None
            self.face_encryption_key = face_encryption_key # Still needed to load existing profiles into RAM
                    

        self.category_mapping = category_mapping or {}
        self.hf_cache_dir = hf_cache_dir
        self.face_crop_dir = face_crop_dir
        self.visualize = visualize

        if device == 'cuda' and torch.cuda.is_available():
            self.device = device
        else :
            logger.info(f"GPU not available. Switching to CPU")
            self.device = 'cpu'

        logger.info(f"ALICE Orchestrator initialized (Target compute device: {self.device})")

    # =========================================================================
    # CORE SEQUENTIAL RUNNER (8GB RAM / VRAM Safe)
    # =========================================================================
    def _execute_pipeline(self,
                          image_paths: List[str],
                          store_in_db: bool,
                          confidence_threshold: float = 0.15,
                          visualize: bool = False,
                          bbox_merge_threshold: float = 0.25,
                          crop_dir: Optional[str] = '',
                          annotation_dir: Optional[str] = '',
                          face_crop_dir: Optional[str] = '',
                          verbose: bool = False
                        ) -> List[Dict[str, Any]]:
        """
        Executes Stage 1 and Stage 2 sequentially by model group so only one
        model ever occupies RAM/VRAM at a time.
        """
        active_db_path = self.db_path if store_in_db else None
        mode_str = "INGEST (SQLite Write)" if store_in_db else "SEARCH (In-Memory Only)"
        logger.info(f"=== Starting ALICE Pipeline [{mode_str}] ===")
        visualize = visualize or self.visualize

        # ---------------------------------------------------------------------
        # PHASE 1: Stage 1 (OWLv2 + SAHI)
        # ---------------------------------------------------------------------
        stage1 = OWLv2Pipeline(category_mapping=self.category_mapping,
                                hf_cache_dir=self.hf_cache_dir,
                                db_path=active_db_path,
                                device=self.device
                               )

        all_detections: List[Dict[str, Any]] = []

        for img_path in image_paths:
            try:
                image_id, metadata, objects_found, viz_img = stage1.process_image(image_path=img_path,
                                                                                  visualize= visualize,
                                                                                  confidence_threshold=confidence_threshold,
                                                                                  bbox_merge_threshold=bbox_merge_threshold,
                                                                                  bbox_merge_metric="IOS",
                                                                                  crop_dir=crop_dir,
                                                                                  annotation_dir=annotation_dir
                                                                                 )
                for idx, obj in enumerate(objects_found):
                    obj["source_image"] = img_path
                    obj["image_id"] = image_id
                    if obj.get("detection_id") is None:
                        obj["detection_id"] = idx + 1

                all_detections.extend(objects_found)
                logger.info(
                    f"[Stage 1] {os.path.basename(img_path)} -> "
                    f"{len(objects_found)} objects detected."
                )
            except Exception as e:
                logger.error(f"[Stage 1] Failed on {img_path}: {e}")

        # Unload Stage 1 before loading Stage 2 models
        stage1.release_vram()
        del stage1
        gc.collect()

        if not all_detections:
            logger.info("No detections found. Pipeline finished.")
            return []

        # Partition crops by Stage 2 destination
        person_objs = [o for o in all_detections if o["category"].lower() == "person"]
        char_objs = [o for o in all_detections if o["category"].lower() == "character"]
        univ_objs = [o for o in all_detections if o["category"].lower() not in ("person", "character")]

        # ---------------------------------------------------------------------
        # PHASE 2A: Person Pipeline (InsightFace buffalo_l + Fernet Vault)
        # ---------------------------------------------------------------------
        if person_objs:
            logger.info(f"[Stage 2A] Processing {len(person_objs)} Person crop(s)...")
            temp_vault_dir = None
            active_face_db = self.face_db_path
            active_face_crop_dir = face_crop_dir or self.face_crop_dir

            # In Search Mode, use a temporary copy of face_vault.db so unseen faces
            # in query images do not register permanent unknown_face_X rows in the vault
            if not store_in_db and self.face_db_path and os.path.exists(self.face_db_path):
                temp_vault_dir = tempfile.mkdtemp(prefix="alice_vault_")
                active_face_db = os.path.join(temp_vault_dir, "face_vault_search.db")
                shutil.copy2(self.face_db_path, active_face_db)

            try:
                p_pipeline = PersonPipeline(
                                            main_db_path=active_db_path,
                                            face_db_path=active_face_db,
                                            encryption_key=self.face_encryption_key,
                                            device="cpu", # CPU recommeded to save VRAM ... onnxruntime-gpu and CUDA version conflicting during dev... 
                                            model_pack="buffalo_l",
                                            similarity_threshold=0.35,
                                            det_score_threshold=0.60,
                                            faces_output_dir=active_face_crop_dir,
                                            insightface_cache_dir=self.hf_cache_dir
                                        )

                for obj in person_objs:
                    try:
                        # Returns List[str], e.g. ["unknown_face_12"], ["person_name"], or ["face_hidden"]
                        assigned_names: List[str] = p_pipeline.process_image(
                                                                            detection_id=obj["detection_id"],
                                                                            person_crop_pil=obj["cropped_img_obj"],
                                                                            save_debug_faces=visualize
                                                                        )
                        obj["stage2_result"] = {
                                                "identities": assigned_names
                                                }
                        logger.info(f"   -> Detection {obj['detection_id']} (Person): {assigned_names}")
                    except Exception as e:
                        logger.error(f"   -> PersonPipeline error on {obj['detection_id']}: {e}")
                    finally:
                        obj["cropped_img_obj"].close()

                if hasattr(p_pipeline, "release_vram"):
                    p_pipeline.release_vram()
                
                if hasattr(p_pipeline, "release_resources"):
                    p_pipeline.release_resources()

                del p_pipeline
                gc.collect()
            finally:
                if temp_vault_dir and os.path.exists(temp_vault_dir):
                    shutil.rmtree(temp_vault_dir, ignore_errors=True)

        # ---------------------------------------------------------------------
        # PHASE 2B: Character Pipeline (CAFormer dbv4-full)
        # ---------------------------------------------------------------------
        if char_objs:
            logger.info(f"[Stage 2B] Processing {len(char_objs)} Character crop(s)...")
            c_pipeline = CharacterPipeline(
                                        hf_cache_dir=self.hf_cache_dir,
                                        db_path=active_db_path,
                                        device=self.device,
                                    )

            for obj in char_objs:
                crop_pil = obj["cropped_img_obj"]
                try:
                    # Returns (character_names_list, classified_tags_dict)
                    result = c_pipeline.process_image(
                                                detection_id=obj["detection_id"],
                                                crop_pil=crop_pil
                                             )
                    if len(result) == 3:
                        character_names_list, classified_tags_dict, caformer_vec = result
                    else:
                        character_names_list, classified_tags_dict = result
                        caformer_vec = None
                        # Extract 768D vector in-memory for Search Mode if not returned by process_crop
                        if not store_in_db and getattr(c_pipeline, "vector_extractor", None) is not None:
                            with torch.no_grad():
                                tensor_in = c_pipeline.img_transforms(crop_pil).unsqueeze(0).to(c_pipeline.device)
                                caformer_vec = c_pipeline.vector_extractor(tensor_in).squeeze().cpu().tolist()

                    obj["stage2_result"] = {
                        "character_names": character_names_list,
                        "classified_tags": dict(classified_tags_dict),
                        "caformer_vector": caformer_vec
                    }
                    logger.info(
                        f"   -> Detection {obj['detection_id']} (Character): "
                        f"Names={character_names_list}"
                    )
                except Exception as e:
                    logger.error(f"   -> CharacterPipeline error on {obj['detection_id']}: {e}")
                finally:
                    crop_pil.close()

            c_pipeline.release_vram()
            del c_pipeline
            gc.collect()

        # ---------------------------------------------------------------------
        # PHASE 2C: Universal Pipeline (Qwen3-VL-4B-Instruct)
        # ---------------------------------------------------------------------
        if univ_objs:
            logger.info(f"[Stage 2C] Processing {len(univ_objs)} Universal crop(s)...")
            u_pipeline = UniversalPipeline(
                                    hf_cache_dir=self.hf_cache_dir,
                                    db_path=active_db_path,
                                    device=self.device,
                                    context_size=2048,
                                    max_output_tokens=256,
                                    temperature=0.1
                                )

            for obj in univ_objs:
                try:
                    # Returns {"category": str, "description": str, "tags": List[str]}
                    parsed_record = u_pipeline.process_crop(
                                                        detection_id=obj["detection_id"],
                                                        crop_pil=obj["cropped_img_obj"],
                                                        category=obj["category"],
                                                        verbose=verbose
                                                    )
                    obj["stage2_result"] = parsed_record
                    logger.info(
                        f"   -> Detection {obj['detection_id']} "
                        f"({obj['category']} -> {parsed_record.get('category')}): "
                        f"Tags={parsed_record.get('tags')}"
                    )
                except Exception as e:
                    logger.error(f"   -> UniversalPipeline error on {obj['detection_id']}: {e}")
                finally:
                    obj["cropped_img_obj"].close()

            u_pipeline.release_vram()
            del u_pipeline
            gc.collect()

        # Remove closed PIL Image objects before returning dictionary payload
        for obj in all_detections:
            obj.pop("cropped_img_obj", None)

        return all_detections

    # =========================================================================
    # MODE 1: DIRECTORY INGESTION (TAG & STORE TO SQLITE)
    # =========================================================================
    def ingest_directory(self,
                        image_dir: str,
                        crop_dir: str,
                        annotation_dir: str,
                        face_crop_dir: str,
                        confidence_threshold: float = 0.15,
                        visualize: bool = False,
                        bbox_merge_threshold: float = 0.25,
                        verbose: bool = False
                    ) -> List[Dict[str, Any]]:
        """Processes all images in a folder and stores detections, vectors, and tags in SQLite."""
        os.makedirs(crop_dir, exist_ok=True)
        os.makedirs(annotation_dir, exist_ok=True)
        os.makedirs(face_crop_dir, exist_ok=True)

        valid_files = [
            os.path.join(image_dir, f) for f in os.listdir(image_dir)
            if os.path.isfile(os.path.join(image_dir, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        if not valid_files:
            logger.warning(f"No valid images found in {image_dir}")
            return []

        return self._execute_pipeline(
                                    image_paths=valid_files,
                                    store_in_db=True,
                                    confidence_threshold=confidence_threshold,
                                    visualize=visualize,
                                    bbox_merge_threshold=bbox_merge_threshold,
                                    crop_dir=crop_dir,
                                    annotation_dir=annotation_dir,
                                    face_crop_dir=face_crop_dir,
                                    verbose=verbose
                                )

    # =========================================================================
    # MODE 2: VISUAL SEARCH (IN-MEMORY EXTRACT + DUCKDB FILTER & RANK)
    # =========================================================================
    def search_by_image(
                    self,
                    query_image_path: str,
                    confidence_threshold: float = 0.15,
                    similarity_threshold: float = 0.60,
                    top_k: int = 10
                ) -> Dict[str, Any]:
        """
        Extracts objects, tags, and vectors from a query image without touching SQLite,
        then queries the database via DuckDB to rank matching images.
        """
        if not os.path.exists(query_image_path):
            raise FileNotFoundError(f"Query image not found: {query_image_path}")

        extracted_objects = self._execute_pipeline(
            image_paths=[query_image_path],
            store_in_db=False,
            confidence_threshold=confidence_threshold,
            visualize=False
        )

        if not extracted_objects:
            return {"query_image": query_image_path, "results": []}

        con = duckdb.connect()
        con.execute("INSTALL sqlite; LOAD sqlite;")
        con.execute(f"ATTACH '{self.db_path}' AS sqlite_db (TYPE sqlite);")

        search_results = []

        for obj in extracted_objects:
            raw_cat = obj["category"].lower()
            s2_data = obj.get("stage2_result", {})

            # -----------------------------------------------------------------
            # ROUTE A: Character Search (Coarse Tag Filter + CAFormer 768D Rank)
            # -----------------------------------------------------------------
            if raw_cat == "character" and s2_data.get("caformer_vector"):
                query_vec = s2_data["caformer_vector"]
                vec_dim = len(query_vec)

                # Exclude isolated "unknown_character_{id}" placeholders from tag filter
                known_names = [
                    n for n in s2_data.get("character_names", [])
                    if not n.lower().startswith("unknown_character")
                ]
                trait_tags = [
                    tag for tag_list in s2_data.get("classified_tags", {}).values()
                    for tag in tag_list
                ]
                search_tags = list(dict.fromkeys(known_names + trait_tags))

                if search_tags:
                    placeholders = ", ".join(["?"] * len(search_tags))
                    sql = f"""
                        WITH tag_candidates AS (
                            SELECT d.detection_id
                            FROM sqlite_db.detections d
                            JOIN sqlite_db.detection_tag_mapping m ON d.detection_id = m.detection_id
                            JOIN sqlite_db.tags t ON m.tag_id = t.tag_id
                            WHERE LOWER(d.category) = 'character'
                              AND d.caformer_vector IS NOT NULL
                              AND d.caformer_vector != '[]'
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
                        )
                        SELECT 
                            c.image_id,
                            dir.dir_path || '/' || i.file_name AS image_path,
                            c.detection_id,
                            c.bbox,
                            list_cosine_similarity(
                                CAST(json(c.caformer_vector) AS FLOAT[{vec_dim}]),
                                CAST(? AS FLOAT[{vec_dim}])
                            ) AS similarity
                        FROM candidate_pool c
                        JOIN sqlite_db.images i ON c.image_id = i.image_id
                        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
                        WHERE similarity >= ?
                        ORDER BY similarity DESC
                        LIMIT ?;
                    """
                    params = [t.lower() for t in search_tags] + [query_vec, similarity_threshold, top_k]
                else:
                    sql = f"""
                        SELECT 
                            d.image_id,
                            dir.dir_path || '/' || i.file_name AS image_path,
                            d.detection_id,
                            d.bbox,
                            list_cosine_similarity(
                                CAST(json(d.caformer_vector) AS FLOAT[{vec_dim}]),
                                CAST(? AS FLOAT[{vec_dim}])
                            ) AS similarity
                        FROM sqlite_db.detections d
                        JOIN sqlite_db.images i ON d.image_id = i.image_id
                        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
                        WHERE LOWER(d.category) = 'character'
                          AND d.caformer_vector IS NOT NULL
                          AND d.caformer_vector != '[]'
                          AND similarity >= ?
                        ORDER BY similarity DESC
                        LIMIT ?;
                    """
                    params = [query_vec, similarity_threshold, top_k]

                rows = con.execute(sql, params).fetchall()
                matches = [
                    {
                        "image_id": r[0],
                        "image_path": r[1],
                        "detection_id": r[2],
                        "bbox": json.loads(r[3]),
                        "similarity": round(float(r[4]), 4)
                    }
                    for r in rows
                ]
                search_results.append({
                    "category": "character",
                    "query_bbox": obj["bbox"],
                    "character_names": s2_data.get("character_names", []),
                    "classified_tags": s2_data.get("classified_tags", {}),
                    "matches": matches
                })

            # -----------------------------------------------------------------
            # ROUTE B: Person Search (Matched Biometric Vault Identities)
            # -----------------------------------------------------------------
            elif raw_cat == "person":
                identities = [
                    name for name in s2_data.get("identities", [])
                    if name != "face_hidden"
                ]
                matches = []
                if identities:
                    placeholders = ", ".join(["?"] * len(identities))
                    sql = f"""
                        SELECT 
                            d.image_id,
                            dir.dir_path || '/' || i.file_name AS image_path,
                            d.detection_id,
                            d.bbox,
                            LIST(DISTINCT t.tag_name) AS matched_identities
                        FROM sqlite_db.detections d
                        JOIN sqlite_db.detection_tag_mapping m ON d.detection_id = m.detection_id
                        JOIN sqlite_db.tags t ON m.tag_id = t.tag_id
                        JOIN sqlite_db.images i ON d.image_id = i.image_id
                        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
                        WHERE LOWER(d.category) = 'person'
                          AND LOWER(t.tag_name) IN ({placeholders})
                        GROUP BY d.image_id, image_path, d.detection_id, d.bbox
                        LIMIT ?;
                    """
                    params = [ident.lower() for ident in identities] + [top_k]
                    rows = con.execute(sql, params).fetchall()
                    matches = [
                        {
                            "image_id": r[0],
                            "image_path": r[1],
                            "detection_id": r[2],
                            "bbox": json.loads(r[3]),
                            "matched_identities": r[4]
                        }
                        for r in rows
                    ]
                search_results.append({
                    "category": "person",
                    "query_bbox": obj["bbox"],
                    "identities": s2_data.get("identities", []),
                    "matches": matches
                })

            # -----------------------------------------------------------------
            # ROUTE C: Universal Search (Normalized Category & Tag Overlap)
            # -----------------------------------------------------------------
            else:
                tags_list = s2_data.get("tags", [])
                norm_category = s2_data.get("category", obj["category"])
                matches = []

                if tags_list:
                    placeholders = ", ".join(["?"] * len(tags_list))
                    sql = f"""
                        SELECT 
                            d.image_id,
                            dir.dir_path || '/' || i.file_name AS image_path,
                            d.detection_id,
                            d.bbox,
                            COUNT(DISTINCT t.tag_id) AS matched_tag_count,
                            LIST(DISTINCT t.tag_name) AS matched_tags
                        FROM sqlite_db.detections d
                        JOIN sqlite_db.detection_tag_mapping m ON d.detection_id = m.detection_id
                        JOIN sqlite_db.tags t ON m.tag_id = t.tag_id
                        JOIN sqlite_db.images i ON d.image_id = i.image_id
                        JOIN sqlite_db.directories dir ON i.dir_id = dir.dir_id
                        WHERE LOWER(t.tag_name) IN ({placeholders})
                          AND (LOWER(t.tag_type) = ? OR LOWER(d.category) = ?)
                        GROUP BY d.image_id, image_path, d.detection_id, d.bbox
                        ORDER BY matched_tag_count DESC
                        LIMIT ?;
                    """
                    params = (
                        [t.lower() for t in tags_list]
                        + [norm_category.lower(), raw_cat, top_k]
                    )
                    rows = con.execute(sql, params).fetchall()
                    matches = [
                        {
                            "image_id": r[0],
                            "image_path": r[1],
                            "detection_id": r[2],
                            "bbox": json.loads(r[3]),
                            "matched_tag_count": r[4],
                            "matched_tags": r[5]
                        }
                        for r in rows
                    ]

                search_results.append({
                    "category": norm_category,
                    "raw_category": obj["category"],
                    "query_bbox": obj["bbox"],
                    "description": s2_data.get("description", ""),
                    "tags": tags_list,
                    "matches": matches
                })

        con.close()
        return {
            "query_image": query_image_path,
            "detected_objects_count": len(extracted_objects),
            "results": search_results
        }

    # =========================================================================
    # MODE 3: HUMAN-IN-THE-LOOP (HITL) IDENTITY RENAMING
    # =========================================================================
    def rename_person_identity(self, old_name: str, new_name: str) -> None:
        """
        Passthrough helper to safely rename a person across both face_vault.db
        and image_pipeline.db, setting is_human_verified = 1.
        """
        p_pipeline = PersonPipeline(
            main_db_path=self.db_path,
            face_db_path=self.face_db_path,
            encryption_key=self.face_encryption_key,
            device="cpu",
            insightface_cache_dir=self.hf_cache_dir
        )
        try:
            p_pipeline.rename_identity(old_name, new_name)
            logger.info(f"HITL Rename complete: '{old_name}' -> '{new_name}'")
        finally:
            del p_pipeline
            gc.collect()


if __name__ == "__main__":
    config = dotenv_values(".env")
    hf_custom_cache_dir = config.get("HF_CUSTOM_CACHE", "./models")
    face_key = config.get("FACE_DB_KEY")

    db_dir = config.get("DB_DIR", "./databases")
    DB_PATH = os.path.join(db_dir, "image_pipeline.db")
    FACE_DB_PATH = os.path.join(db_dir, "face_vault.db")

    IMAGE_DIR = config.get("IMAGES", "images")
    CROP_DIR = os.path.join(IMAGE_DIR, "cropped")
    FACE_CROP_DIR = os.path.join(CROP_DIR, "faces")
    ANNOTATION_DIR = os.path.join(IMAGE_DIR, "annotations")

    with open("./category_mappings.json", "r", encoding="utf-8") as f:
        category_mapping = json.load(f)

    orchestrator = ALICE_Orchestrator(
                                    db_path=DB_PATH,
                                    face_db_path=FACE_DB_PATH,
                                    face_encryption_key=face_key,
                                    category_mapping=category_mapping,
                                    hf_cache_dir=hf_custom_cache_dir,
                                    face_crop_dir=FACE_CROP_DIR,
                                    mode = 'store',
                                    visualize=True
                                )

    # Toggle between "ingest" and "search"
    RUN_MODE = "ingest"

    if RUN_MODE == "ingest":
        orchestrator.ingest_directory(
            image_dir=IMAGE_DIR,
            crop_dir=CROP_DIR,
            face_crop_dir=FACE_CROP_DIR,
            annotation_dir=ANNOTATION_DIR,
            confidence_threshold=0.15,
            visualize=True,
            bbox_merge_threshold=0.25
        )
    elif RUN_MODE == "search":
        query_img = os.path.join(IMAGE_DIR, "sample12.jpg")
        results = orchestrator.search_by_image(
            query_image_path=query_img,
            confidence_threshold=0.15,
            similarity_threshold=0.60,
            top_k=5
        )
        print(json.dumps(results, indent=2))