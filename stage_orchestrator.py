import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from pathlib import Path

import gc
import json
import logging
from typing import Dict, Any, List, Optional, Set
import threading

import torch
from dotenv import dotenv_values

from pipeline.stage_1.stage1_inference import OWLv2Pipeline
from pipeline.embedding import ImageEmbedder
from pipeline.stage_2.person.stage2_person import PersonPipeline
from pipeline.stage_2.character.stage2_character import CharacterPipeline
from pipeline.stage_2.universal.stage2_universal import UniversalPipeline
from pipeline.search import SearchEngine
from pipeline.search.weight_registry import WeightRegistry

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

project_root = Path(__file__).resolve().parent


class SearchCancelledError(Exception):
    """Raised when a search is cancelled mid-pipeline."""
    pass


def _check_cancelled(cancel_event: threading.Event | None, stage: str = "") -> None:
    if cancel_event is not None and cancel_event.is_set():
        where = f" during {stage}" if stage else ""
        logger.info(f"[CANCEL] Cancellation signal detected{where}. Stopping pipeline...")
        raise SearchCancelledError(f"Search cancelled by user{where}.")


class ALICE_Orchestrator:
    """
    Unified Stage 1, SigLIP 2 Embedder, & Stage 2 ML Orchestrator for ALICE.
    Manages sequential VRAM-safe model execution with SHA-256 resume tracking for:
      1. Ingestion Mode (SQLite write + incremental completion commits)
      2. Multimodal Search Mode (Zero-write extraction -> SearchEngine)
      3. HITL Face Identity Renaming
    """

    def __init__(self,
                 db_path: str,
                 face_db_path: str,
                 face_encryption_key: str,
                 category_mapping: Dict[str, str],
                 hf_cache_dir: Optional[str] = '',
                 face_crop_dir: Optional[str] = '',
                 embedder_model_id: str = "large",
                 auto_fallback_to_base: bool = False,
                 device: Optional[str] = 'cuda',
                 visualize: Optional[bool] = False,
                 mode: Optional[str] = 'search',  # 'store' / 'ingest' / 'search'
                 weights_file: Optional[str] = ''
                 ):
        self.mode = (mode or 'search').strip().lower()
        self.is_store_mode = self.mode in ('store', 'ingest')

        self.db_path = db_path
        self.face_db_path = face_db_path
        self.face_encryption_key = face_encryption_key
        self.category_mapping = category_mapping or {}
        self.valid_short_categories = list(dict.fromkeys(self.category_mapping.values()))
        self.hf_cache_dir = hf_cache_dir
        self.face_crop_dir = face_crop_dir
        self.embedder_model_id = embedder_model_id
        self.auto_fallback_to_base = auto_fallback_to_base
        self.visualize = bool(visualize)

        resolved_weights = (
            weights_file.strip()
            if isinstance(weights_file, str) and weights_file.strip()
            else str(project_root / "configs" / "scoring_weights.json")
        )
        self.weight_registry = WeightRegistry(weights_path=resolved_weights)

        if device in ('cuda', 'gpu') and torch.cuda.is_available():
            self.device = 'cuda'
        else:
            if device in ('cuda', 'gpu'):
                logger.info("GPU not available. Switching to CPU.")
            self.device = 'cpu'

        self.search_engine = SearchEngine(
            db_path=self.db_path,
            weight_registry=self.weight_registry
        )

        weights_ver = self.weight_registry.get_config().get("version", "default")
        mode_msg = "STORE (writes enabled)" if self.is_store_mode else "SEARCH (zero-write)"
        logger.info(
            f"ALICE Orchestrator initialized [{mode_msg}] on {self.device} "
            f"(embedder='{self.embedder_model_id}', weights_v='{weights_ver}')"
        )

    # =========================================================================
    # CORE SEQUENTIAL RUNNER (8GB VRAM / 16GB RAM Safe)
    # =========================================================================
    def _execute_pipeline(self,
                          image_paths: List[str],
                          store_in_db: bool,
                          file_hash_map: Optional[Dict[str, str]] = None,
                          text_query: Optional[str] = None,
                          confidence_threshold: float = 0.22,
                          foreground_threshold: float = 0.14,
                          visualize: bool = False,
                          bbox_merge_threshold: float = 0.25,
                          crop_dir: Optional[str] = '',
                          annotation_dir: Optional[str] = '',
                          face_crop_dir: Optional[str] = '',
                          verbose: bool = False,
                          cancel_event: threading.Event | None = None,
                          ) -> Dict[str, Any]:
        """Runs Stage 1A -> SigLIP 2 Embedder -> Stage 2 sequentially (one heavy model in VRAM at a time)."""
        active_db_path = self.db_path if store_in_db else None
        visualize = visualize or (self.visualize if store_in_db else False)
        logger.info(f"=== Starting ALICE Pipeline [{'INGEST' if store_in_db else 'SEARCH'}] ===")

        _check_cancelled(cancel_event, "_execute_pipeline:start")

        if not image_paths and text_query:
            return self._run_text_only_extraction(
                text_query,
                verbose=verbose,
                cancel_event=cancel_event
            )

        staged_images: List[Dict[str, Any]] = []
        image_records: List[Dict[str, Any]] = []
        all_detections: List[Dict[str, Any]] = []
        text_vectors: List[List[float]] = []
        text_expansion: Dict[str, Any] = {}
        failed_image_ids: Set[int] = set()

        # ---------------------------------------------------------------------
        # PHASE 1A: Stage 1 Object Detection & Cropping (OWLv2 + SAHI)
        # ---------------------------------------------------------------------
        stage1 = OWLv2Pipeline(
            category_mapping=self.category_mapping,
            hf_cache_dir=self.hf_cache_dir,
            db_path=None,  # Persisted in Phase 1B once SigLIP 2 embeddings are attached
            device=self.device
        )
        try:
            for img_path in image_paths:
                try:
                    _check_cancelled(cancel_event, "Stage1 : processing image")
                    _, metadata, objects_found, _ = stage1.process_image(
                        image_path=img_path,
                        crop_dir=crop_dir if store_in_db else "",
                        annotation_dir=annotation_dir if store_in_db else "",
                        visualize=visualize,
                        confidence_threshold=confidence_threshold,
                        foreground_threshold=foreground_threshold,
                        bbox_merge_threshold=bbox_merge_threshold,
                        bbox_merge_metric="IOU",
                        auto_save=False
                    )
                    staged_images.append({
                        "source_image": img_path,
                        "metadata": metadata,
                        "detections": objects_found
                    })
                except SearchCancelledError:
                    raise
                except Exception as e:
                    logger.error(f"[Stage 1A] Failed on {img_path}: {e}")
        finally:
            stage1.release_vram()
            del stage1
            gc.collect()

        # ---------------------------------------------------------------------
        # PHASE 1B: Multimodal Embeddings (SigLIP 2) + SQLite Persistence
        # ---------------------------------------------------------------------
        embedder = ImageEmbedder(
            model_id=self.embedder_model_id,
            hf_cache_dir=self.hf_cache_dir,
            device=self.device,
            use_fp16=True,
            auto_fallback_to_base=self.auto_fallback_to_base
        )
        try:
            for item in staged_images:
                _check_cancelled(cancel_event, "Stage1 : Embedding image")

                img_path = item["source_image"]
                dets = item["detections"]
                try:
                    # Use mirror pooling during search for flip/edit invariance
                    global_vector = embedder.embed_image(
                        img_path,
                        include_mirror=not store_in_db
                    )

                    if dets:
                        crop_pils = [d["cropped_img_obj"] for d in dets]
                        crop_vecs = embedder.embed_images_batch(crop_pils, batch_size=8)
                        for det, vec in zip(dets, crop_vecs):
                            det["local_vector"] = vec

                    if store_in_db and active_db_path:
                        image_id, dets = OWLv2Pipeline.save_to_database(
                            db_path=active_db_path,
                            image_path=img_path,
                            metadata=item["metadata"],
                            global_vector=global_vector,
                            objects_found=dets,
                            file_hash=(file_hash_map or {}).get(img_path)
                        )
                    else:
                        image_id = None
                        for idx, det in enumerate(dets):
                            det["image_id"] = None
                            if det.get("detection_id") is None:
                                det["detection_id"] = idx + 1

                    for det in dets:
                        det["source_image"] = img_path

                    image_records.append({
                        "image_id": image_id,
                        "source_image": img_path,
                        "metadata": item["metadata"],
                        "global_vector": global_vector
                    })
                    all_detections.extend(dets)

                except SearchCancelledError:
                    raise
                except Exception as e:
                    logger.error(f"[Stage 1B] Embedding/Save failed on {img_path}: {e}")
                    for det in dets:
                        if det.get("cropped_img_obj") is not None:
                            det["cropped_img_obj"].close()

            if text_query and text_query.strip():
                t_vec = embedder.embed_text(text_query.strip())
                if t_vec:
                    text_vectors.append(t_vec)
        finally:
            embedder.release_vram()
            del embedder
            gc.collect()

        # Partition crops for Stage 2
        person_objs = [o for o in all_detections if o["category"].lower() == "person"]
        char_objs = [o for o in all_detections if o["category"].lower() == "character"]
        univ_objs = [o for o in all_detections if o["category"].lower() not in ("person", "character")]

        # PHASE 2A: Person Pipeline (InsightFace buffalo_l + Fernet Vault)
        if person_objs:
            _check_cancelled(cancel_event, "Stage2: Person starting")

            self._run_stage2_person(
                person_objs=person_objs,
                active_db_path=active_db_path,
                store_in_db=store_in_db,
                face_crop_dir=face_crop_dir,
                visualize=visualize,
                failed_image_ids=failed_image_ids
            )
            _check_cancelled(cancel_event, "Stage2: Person ending")

        # PHASE 2B: Character Pipeline (CAFormer dbv4-full)
        if char_objs:
            _check_cancelled(cancel_event, "Stage2: Character starting")

            self._run_stage2_character(
                char_objs=char_objs,
                active_db_path=active_db_path,
                failed_image_ids=failed_image_ids
            )
            _check_cancelled(cancel_event, "Stage2: Character ending")

        # PHASE 2C: Universal Pipeline (Qwen3-VL Crops + Optional Hybrid Text Expansion)
        if univ_objs or (text_query and text_query.strip()):
            _check_cancelled(cancel_event, "Stage2: Universal starting")

            text_expansion = self._run_stage2_universal(
                univ_objs=univ_objs,
                active_db_path=active_db_path,
                text_query=text_query,
                verbose=verbose,
                failed_image_ids=failed_image_ids
            )
            _check_cancelled(cancel_event, "Stage2: Universal ending")

        # Mark all completely processed images as is_processed = 1
        if store_in_db and active_db_path:
            completed_ids = [
                rec["image_id"]
                for rec in image_records
                if rec.get("image_id") is not None and rec["image_id"] not in failed_image_ids
            ]
            OWLv2Pipeline.mark_images_processed(active_db_path, completed_ids)
            if failed_image_ids:
                logger.warning(
                    f"{len(failed_image_ids)} image(s) encountered Stage 2 errors and remain "
                    "is_processed=0 so they will be retried automatically on the next run."
                )

        for obj in all_detections:
            obj.pop("cropped_img_obj", None)

        return {
            "images": image_records,
            "detections": all_detections,
            "text_expansion": text_expansion,
            "text_vectors": text_vectors
        }

    def _run_text_only_extraction(self,
                                  text_query: str,
                                  verbose: bool = False,
                                  cancel_event: threading.Event | None = None) -> Dict[str, Any]:
        """Fast path for Text-Only search: Qwen (no vision projector) -> SigLIP 2 text encoder."""
        _check_cancelled(cancel_event, "Text only: QWEN starting")

        u_pipeline = UniversalPipeline(
            hf_cache_dir=self.hf_cache_dir,
            db_path=None,
            device=self.device,
            context_size=512,
            max_output_tokens=128,
            temperature=0.1,
            load_vision=False
        )
        try:
            text_expansion = u_pipeline.expand_text_query(
                text_query=text_query,
                valid_categories=self.valid_short_categories or None,
                verbose=verbose
            )
        finally:
            u_pipeline.release_vram()
            del u_pipeline
            gc.collect()

        _check_cancelled(cancel_event, "Text only: Siglip starting")

        text_vectors: List[List[float]] = []
        embedder = ImageEmbedder(
            model_id=self.embedder_model_id,
            hf_cache_dir=self.hf_cache_dir,
            device=self.device,
            use_fp16=True,
            auto_fallback_to_base=self.auto_fallback_to_base
        )
        try:
            for phrase in (text_expansion.get("visual_queries") or [text_query.strip()]):
                _check_cancelled(cancel_event, "text_only:embedding_phrases")
                vec = embedder.embed_text(phrase)
                if vec:
                    text_vectors.append(vec)
        finally:
            embedder.release_vram()
            del embedder
            gc.collect()

        return {
            "images": [],
            "detections": [],
            "text_expansion": text_expansion,
            "text_vectors": text_vectors
        }

    def _run_stage2_person(self,
                           person_objs: List[Dict[str, Any]],
                           active_db_path: Optional[str],
                           store_in_db: bool,
                           face_crop_dir: Optional[str],
                           visualize: bool,
                           failed_image_ids: Optional[Set[int]] = None) -> None:
        logger.info(f"[Stage 2A] Processing {len(person_objs)} Person crop(s)...")
        p_pipeline = PersonPipeline(
            main_db_path=active_db_path,
            face_db_path=self.face_db_path,
            encryption_key=self.face_encryption_key,
            device="cpu",
            model_pack="buffalo_l",
            similarity_threshold=0.35,
            det_score_threshold=0.60,
            faces_output_dir=(face_crop_dir or self.face_crop_dir) if store_in_db else None,
            insightface_cache_dir=self.hf_cache_dir,
            read_only=not store_in_db
        )
        try:
            for obj in person_objs:
                try:
                    if store_in_db:
                        names = p_pipeline.process_image(
                            detection_id=obj["detection_id"],
                            person_crop_pil=obj["cropped_img_obj"],
                            save_debug_faces=visualize
                        )
                        obj["stage2_result"] = {"identities": names, "face_matches": []}
                    else:
                        face_matches = p_pipeline.search_crop(obj["cropped_img_obj"], top_k_identities=3)
                        names = [m["matched_identity"] for m in face_matches if m.get("matched_identity")]
                        obj["stage2_result"] = {
                            "identities": names if names else (["face_hidden"] if not face_matches else []),
                            "face_matches": face_matches
                        }
                except Exception as e:
                    logger.error(f"   -> PersonPipeline error on {obj['detection_id']}: {e}")
                    if failed_image_ids is not None and obj.get("image_id") is not None:
                        failed_image_ids.add(obj["image_id"])
                finally:
                    obj["cropped_img_obj"].close()
        finally:
            p_pipeline.release_resources()
            del p_pipeline
            gc.collect()

    def _run_stage2_character(self,
                              char_objs: List[Dict[str, Any]],
                              active_db_path: Optional[str],
                              failed_image_ids: Optional[Set[int]] = None) -> None:
        logger.info(f"[Stage 2B] Processing {len(char_objs)} Character crop(s)...")
        c_pipeline = CharacterPipeline(
            hf_cache_dir=self.hf_cache_dir,
            db_path=active_db_path,
            device=self.device
        )
        try:
            for obj in char_objs:
                crop_pil = obj["cropped_img_obj"]
                try:
                    names, tags, vec = c_pipeline.process_image(obj["detection_id"], crop_pil)
                    obj["stage2_result"] = {
                        "character_names": names,
                        "classified_tags": dict(tags),
                        "caformer_vector": vec
                    }
                except Exception as e:
                    logger.error(f"   -> CharacterPipeline error on {obj['detection_id']}: {e}")
                    if failed_image_ids is not None and obj.get("image_id") is not None:
                        failed_image_ids.add(obj["image_id"])
                finally:
                    crop_pil.close()
        finally:
            c_pipeline.release_vram()
            del c_pipeline
            gc.collect()

    def _run_stage2_universal(self,
                              univ_objs: List[Dict[str, Any]],
                              active_db_path: Optional[str],
                              text_query: Optional[str],
                              verbose: bool,
                              failed_image_ids: Optional[Set[int]] = None) -> Dict[str, Any]:
        load_vision = bool(univ_objs)
        logger.info(f"[Stage 2C] Loading Qwen3-VL (vision={load_vision}) for {len(univ_objs)} crop(s)...")
        text_expansion: Dict[str, Any] = {}

        u_pipeline = UniversalPipeline(
            hf_cache_dir=self.hf_cache_dir,
            db_path=active_db_path,
            device=self.device,
            context_size=2048 if load_vision else 512,
            max_output_tokens=256 if load_vision else 128,
            temperature=0.1,
            load_vision=load_vision
        )
        try:
            for obj in univ_objs:
                try:
                    obj["stage2_result"] = u_pipeline.process_crop(
                        detection_id=obj["detection_id"],
                        crop_pil=obj["cropped_img_obj"],
                        category=obj["category"],
                        verbose=verbose
                    )
                except Exception as e:
                    logger.error(f"   -> UniversalPipeline error on {obj['detection_id']}: {e}")
                    if failed_image_ids is not None and obj.get("image_id") is not None:
                        failed_image_ids.add(obj["image_id"])
                finally:
                    obj["cropped_img_obj"].close()

            if text_query and text_query.strip():
                text_expansion = u_pipeline.expand_text_query(
                    text_query=text_query.strip(),
                    valid_categories=self.valid_short_categories or None,
                    verbose=verbose
                )
        finally:
            u_pipeline.release_vram()
            del u_pipeline
            gc.collect()

        return text_expansion

    # =========================================================================
    # PUBLIC MODES: INGEST, SEARCH, HITL
    # =========================================================================
    def ingest_directory(self,
                         image_dir: str,
                         crop_dir: str,
                         annotation_dir: str,
                         face_crop_dir: str,
                         confidence_threshold: float = 0.15,
                         visualize: bool = False,
                         bbox_merge_threshold: float = 0.25,
                         batch_size: int = 100,
                         verbose: bool = False) -> List[Dict[str, Any]]:
        """
        Ingests a directory of images in incremental chunks (`batch_size`).
        Already-processed files (matched by SHA-256 `file_hash` with `is_processed=1`)
        are skipped automatically before loading any ML models.
        """
        if not self.is_store_mode:
            raise PermissionError("ingest_directory() requires mode='store'.")

        os.makedirs(crop_dir, exist_ok=True)
        os.makedirs(annotation_dir, exist_ok=True)
        os.makedirs(face_crop_dir, exist_ok=True)

        valid_files = sorted([
            os.path.join(image_dir, f) for f in os.listdir(image_dir)
            if os.path.isfile(os.path.join(image_dir, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        if not valid_files:
            logger.warning(f"No valid images found in {image_dir}")
            return []

        pending_items, skipped_count = OWLv2Pipeline.filter_unprocessed_files(self.db_path, valid_files)
        logger.info(
            f"Ingestion Scan: {len(valid_files)} total | "
            f"{skipped_count} skipped (already processed) | {len(pending_items)} to process"
        )
        if not pending_items:
            logger.info("All images are already completely processed. Nothing to do.")
            return []

        chunk_size = max(1, int(batch_size))
        total_chunks = (len(pending_items) + chunk_size - 1) // chunk_size
        all_ingested_detections: List[Dict[str, Any]] = []

        for chunk_idx in range(total_chunks):
            chunk = pending_items[chunk_idx * chunk_size:(chunk_idx + 1) * chunk_size]
            logger.info(f"--- Processing Batch {chunk_idx + 1}/{total_chunks} ({len(chunk)} image(s)) ---")

            chunk_paths = [p for p, _ in chunk]
            chunk_hashes = {p: h for p, h in chunk}

            payload = self._execute_pipeline(
                image_paths=chunk_paths,
                store_in_db=True,
                file_hash_map=chunk_hashes,
                confidence_threshold=confidence_threshold,
                visualize=visualize,
                bbox_merge_threshold=bbox_merge_threshold,
                crop_dir=crop_dir,
                annotation_dir=annotation_dir,
                face_crop_dir=face_crop_dir,
                verbose=verbose
            )
            all_ingested_detections.extend(payload["detections"])

        return all_ingested_detections

    def multimodal_search(self,
                          query_image_path: Optional[str] = None,
                          text_query: Optional[str] = None,
                          min_score: float = 0.45,
                          top_k: int = 12,
                          detection_confidence: float = 0.15,
                          require_text_match: bool = False,
                          image_weight: Optional[float] = None,
                          text_weight: Optional[float] = None,
                          verbose: bool = False,
                          cancel_event: threading.Event | None = None,
                          ) -> Dict[str, Any]:
        """
        Unified search across Image-Only, Text-Only, and Hybrid modes.
        - min_score: Final calibrated [0.0, 1.0] cutoff applied consistently to all modes.
        - detection_confidence: Stage 1 OWLv2 object detection threshold (image/hybrid only).
        - image_weight / text_weight: Leave as None to use trained RankNet ratios automatically.
        """
        has_image = bool(query_image_path and query_image_path.strip())
        has_text = bool(text_query and text_query.strip())

        if not has_image and not has_text:
            raise ValueError("Provide at least one of query_image_path or text_query.")
        if has_image and not os.path.exists(query_image_path):
            raise FileNotFoundError(f"Query image not found: {query_image_path}")

        try:
            _check_cancelled(cancel_event, "multimodal_search:start")

            extracted = self._execute_pipeline(
                image_paths=[query_image_path] if has_image else [],
                store_in_db=False,
                text_query=text_query.strip() if has_text else None,
                confidence_threshold=detection_confidence,
                visualize=False,
                verbose=verbose,
                cancel_event=cancel_event
            )
            _check_cancelled(cancel_event, "multimodal_search:pre_search_engine")

            return self.search_engine.search(
                extracted=extracted,
                query_image_path=query_image_path if has_image else None,
                text_query=text_query.strip() if has_text else None,
                min_score=min_score,
                top_k=top_k,
                require_text_match=require_text_match,
                image_weight=image_weight,
                text_weight=text_weight,
            )
        except SearchCancelledError:
            logger.info("[CANCEL] multimodal_search aborted cleanly.")
            return {
                "search_mode": "cancelled",
                "query_image": query_image_path,
                "text_query": text_query,
                "total_matches": 0,
                "matches": [],
                "cancelled": True,
            }

    def search_by_image(self,
                        query_image_path: str,
                        min_score: float = 0.45,
                        top_k: int = 10,
                        detection_confidence: float = 0.15) -> Dict[str, Any]:
        return self.multimodal_search(
            query_image_path=query_image_path,
            min_score=min_score,
            top_k=top_k,
            detection_confidence=detection_confidence
        )

    def rename_person_identity(self, old_name: str, new_name: str) -> None:
        p_pipeline = PersonPipeline(
            main_db_path=self.db_path,
            face_db_path=self.face_db_path,
            encryption_key=self.face_encryption_key,
            device="cpu",
            insightface_cache_dir=self.hf_cache_dir,
            read_only=False
        )
        try:
            p_pipeline.rename_identity(old_name, new_name)
            logger.info(f"HITL Rename complete: '{old_name}' -> '{new_name}'")
        finally:
            p_pipeline.release_resources()
            del p_pipeline
            gc.collect()

if __name__ == "__main__":
    def print_search_results(results: Dict[str, Any], dump_json_path: Optional[str] = "search_debug.json") -> None:
        if dump_json_path:
            with open(dump_json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

        qa = results.get("query_analysis", {})
        print("\n" + "=" * 84)
        print(
            f"MODE: {results['search_mode'].upper()} | DIM: {qa.get('embedding_dim')} | "
            f"QUERY DETECTIONS: {len(qa.get('detected_objects', []))} | "
            f"MATCHES: {results['total_matches']}"
        )
        if qa.get("text_expansion"):
            print(f"TEXT EXPANSION: {qa['text_expansion']}")
        print("=" * 84)

        for rank, m in enumerate(results.get("matches", []), start=1):
            fname = os.path.basename(m["image_path"])
            reasons = ", ".join(m.get("match_reasons", [])[:3])
            print(
                f"#{rank:<2} [ID:{m['image_id']:<3}] {fname:<26} "
                f"Final={m['final_score']:.4f} (Vis={m['visual_score']:.4f}, Txt={m['text_score']:.4f}) "
                f"| {reasons}"
            )
        if dump_json_path:
            print(f"\nFull detailed payload saved to: {dump_json_path}")

    config = dotenv_values(".env")
    hf_custom_cache_dir = config.get("HF_CUSTOM_CACHE", "./models")
    face_key = config.get("FACE_DB_KEY")
    embedder_tier = config.get("EMBEDDER_TIER", "large")  # "large" (1024-D) or "base" (768-D)

    db_dir = config.get("DB_DIR", "./databases")
    DB_PATH = os.path.join(db_dir, "image_pipeline.db")
    FACE_DB_PATH = os.path.join(db_dir, "face_vault.db")

    IMAGE_DIR = config.get("IMAGES", "images")
    CROP_DIR = os.path.join(IMAGE_DIR, "cropped")
    FACE_CROP_DIR = os.path.join(CROP_DIR, "faces")
    ANNOTATION_DIR = os.path.join(IMAGE_DIR, "annotations")

    with open("./category_mappings.json", "r", encoding="utf-8") as f:
        category_mapping = json.load(f)

    # Toggle: "ingest", "image_search", "text_search", "hybrid_search"
    RUN_MODE = "ingest"
    # RUN_MODE = "image_search"
    # RUN_MODE = "text_search"
    # RUN_MODE = "hybrid_search"

    orchestrator = ALICE_Orchestrator(
        db_path=DB_PATH,
        face_db_path=FACE_DB_PATH,
        face_encryption_key=face_key,
        category_mapping=category_mapping,
        hf_cache_dir=hf_custom_cache_dir,
        face_crop_dir=FACE_CROP_DIR,
        embedder_model_id=embedder_tier,
        auto_fallback_to_base=False,
        mode="store" if RUN_MODE == "ingest" else "search",
        visualize=(RUN_MODE == "ingest")
    )
    results = {}
    # if RUN_MODE == "ingest":
    #     orchestrator.ingest_directory(
    #         image_dir=IMAGE_DIR,
    #         crop_dir=CROP_DIR,
    #         face_crop_dir=FACE_CROP_DIR,
    #         annotation_dir=ANNOTATION_DIR,
    #         confidence_threshold=0.15,
    #         visualize=True,
    #         bbox_merge_threshold=0.25,
    #         verbose=True
    #     )
    if RUN_MODE == "ingest":
        # INGESTING TRAINING DATASET
        TRAIN_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data")
        SHARED_CROP_DIR = os.path.join(TRAIN_ROOT, "_artifacts", "cropped")
        SHARED_FACE_DIR = os.path.join(SHARED_CROP_DIR, "faces")
        SHARED_ANN_DIR = os.path.join(TRAIN_ROOT, "_artifacts", "annotations")

        for entry in sorted(os.listdir(TRAIN_ROOT)):
            cat_dir = os.path.join(TRAIN_ROOT, entry)
            if not os.path.isdir(cat_dir) or entry.startswith("_"):
                continue

            print(f"\n>>> Ingesting category folder: {entry}")
            orchestrator.ingest_directory(
                image_dir=cat_dir,
                crop_dir=SHARED_CROP_DIR,
                face_crop_dir=SHARED_FACE_DIR,
                annotation_dir=SHARED_ANN_DIR,
                confidence_threshold=0.15,
                visualize=True,
                bbox_merge_threshold=0.25,
                verbose=True
            )
    elif RUN_MODE == "image_search":
        results = orchestrator.multimodal_search(
            query_image_path=os.path.join(IMAGE_DIR, "ai_for_query.jpg"),
            # query_image_path=os.path.join(IMAGE_DIR, "sample13_edited.jpg"),
            # query_image_path=os.path.join(IMAGE_DIR, "sample33.jpg"),
            min_score=0.30,
            top_k=10,
            verbose=True
        )
    elif RUN_MODE == "text_search":
        results = orchestrator.multimodal_search(
            text_query="sports car",
            # text_query="red anime character",
            # text_query="Tifa standing",
            # text_query="blue sky outdoors",
            min_score=0.4,
            top_k=10,
            verbose=True
        )
    elif RUN_MODE == "hybrid_search":
        results = orchestrator.multimodal_search(
            query_image_path=os.path.join(IMAGE_DIR, "modi_for_query.jpg"),
            # text_query="blue sky outdoors",
            text_query="this person with indian flag",
            min_score=0.45,
            require_text_match=True, # OPTIONAL, CAN ADD AS OPTION IN UI
            top_k=10,
            verbose=True
        )

        # print(json.dumps(results, indent=2))
    print_search_results(results)