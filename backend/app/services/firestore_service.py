"""Firebase Admin SDK (Firestore) persistence and caching service with optional local fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import firebase_admin
from firebase_admin import credentials, firestore

from app.config import Settings
from app.schemas.models import (
    DepthType,
    ModeType,
    SearchResult,
    ShowcaseItem,
    UrduTranslationBundle,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

SEARCHES_COLLECTION = "searches"
PAPERS_COLLECTION = "papers"
SHOWCASE_COLLECTION = "showcase_queries"


def make_cache_key(mode: ModeType, depth: DepthType, english_query: str) -> str:
    """Create a deterministic cache key from mode, depth, and normalized English query."""
    norm = re.sub(r"\s+", " ", english_query.strip().lower())
    raw = f"{mode}:{depth}:{norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class FirestoreService:
    """Handles reading/writing cached searches, analyzed papers, Urdu translations, and showcases."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._db: Optional[Any] = None
        default_dir = Path(__file__).resolve().parents[2]
        in_managed_container = any(
            os.environ.get(var) for var in ("VERCEL", "VERCEL_ENV", "K_SERVICE", "SPACE_ID")
        )
        if in_managed_container:
            self._local_cache_path = Path("/tmp/.local_firestore_cache.json")
        elif not os.access(default_dir, os.W_OK):
            self._local_cache_path = Path(tempfile.gettempdir()) / ".local_firestore_cache.json"
        else:
            self._local_cache_path = default_dir / ".local_firestore_cache.json"
        self.storage_mode: str = "uninitialized"
        self._init_backend()

    def _init_backend(self) -> None:
        """Initialize Firebase Admin Firestore client, or fall back to ADC / local JSON cache."""
        created_app = None
        try:
            if not firebase_admin._apps:
                cred = None
                raw_json = (
                    self.settings.firebase_service_account_json.strip()
                    or self.settings.firebase_credentials_json.strip()
                )
                if raw_json:
                    cred_dict = json.loads(raw_json)
                    if isinstance(cred_dict.get("private_key"), str):
                        cred_dict["private_key"] = cred_dict["private_key"].replace("\\n", "\n")
                    cred = credentials.Certificate(cred_dict)
                elif self.settings.firebase_credentials_path.strip():
                    cred_path = Path(self.settings.firebase_credentials_path).expanduser()
                    if cred_path.exists():
                        cred = credentials.Certificate(str(cred_path))
                    else:
                        raise FileNotFoundError(f"Firebase credentials file not found: {cred_path}")
                else:
                    # Fall back to Google Application Default Credentials (Cloud Run service account / GCE metadata)
                    cred = credentials.ApplicationDefault()

                options = {}
                if self.settings.firestore_project_id:
                    options["projectId"] = self.settings.firestore_project_id
                created_app = firebase_admin.initialize_app(cred, options or None)
                self._db = firestore.client()
                self.storage_mode = "firestore"
                logger.info("Connected to Google Cloud Firestore via Firebase Admin SDK.")
                return
            else:
                self._db = firestore.client()
                self.storage_mode = "firestore"
                return
        except Exception as exc:
            if created_app is not None:
                try:
                    firebase_admin.delete_app(created_app)
                except Exception:
                    pass
            if not self.settings.allow_local_cache_fallback:
                raise
            logger.warning("Firestore initialization failed (%s); using local JSON fallback.", exc)

        if self.settings.allow_local_cache_fallback:
            self.storage_mode = "local_fallback"
            logger.warning(
                "No Firebase credentials configured. Using local JSON fallback at %s.",
                self._local_cache_path,
            )
        else:
            raise RuntimeError(
                "Firestore credentials are required when ALLOW_LOCAL_CACHE_FALLBACK=false."
            )

    # ------------------------------------------------------------------
    # Local fallback helpers (used only when Firestore creds are absent)
    # ------------------------------------------------------------------

    def _read_local_store(self) -> Dict[str, Dict[str, Any]]:
        if not self._local_cache_path.exists():
            return {"searches": {}, "papers": {}, "showcase_queries": {}}
        try:
            data = json.loads(self._local_cache_path.read_text(encoding="utf-8"))
            data.setdefault("searches", {})
            data.setdefault("papers", {})
            data.setdefault("showcase_queries", {})
            return data
        except Exception:
            return {"searches": {}, "papers": {}, "showcase_queries": {}}

    def _write_local_store(self, data: Dict[str, Dict[str, Any]]) -> None:
        self._local_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._local_cache_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def get_cached_search(self, cache_key: str) -> Optional[SearchResult]:
        """Fetch a cached SearchResult by cache_key."""
        return await asyncio.to_thread(self._get_cached_search_sync, cache_key)

    def _get_cached_search_sync(self, cache_key: str) -> Optional[SearchResult]:
        doc_data: Optional[Dict[str, Any]] = None
        if self._db is not None:
            snap = self._db.collection(SEARCHES_COLLECTION).document(cache_key).get()
            if snap.exists:
                doc_data = snap.to_dict()
        else:
            store = self._read_local_store()
            doc_data = store["searches"].get(cache_key)

        if not doc_data:
            return None
        doc_data["from_cache"] = True
        return SearchResult.model_validate(doc_data)

    async def save_search_result(self, result: SearchResult) -> None:
        """Persist SearchResult, analyzed papers (with quote status), and showcase metadata."""
        await asyncio.to_thread(self._save_search_result_sync, result)

    def _save_search_result_sync(self, result: SearchResult) -> None:
        result.updated_at = utc_now_iso()
        payload = result.model_dump(mode="json")
        payload["from_cache"] = False

        if self._db is not None:
            batch = self._db.batch()
            search_ref = self._db.collection(SEARCHES_COLLECTION).document(result.cache_key)
            batch.set(search_ref, payload)

            for paper in result.papers:
                paper_ref = self._db.collection(PAPERS_COLLECTION).document(paper.paper_id)
                paper_doc = paper.model_dump(mode="json")
                paper_doc["updated_at"] = result.updated_at
                batch.set(paper_ref, paper_doc, merge=True)

            if result.is_showcase and result.showcase_label:
                showcase_item = ShowcaseItem(
                    cache_key=result.cache_key,
                    label=result.showcase_label,
                    tag=result.showcase_tag or "Showcase",
                    mode=result.mode,
                    depth=result.depth,
                    original_query=result.original_query,
                    english_query=result.english_query,
                    detected_language=result.detected_language,
                    verdict_summary_text=result.verdict_summary_text,
                    full_text_coverage_text=result.full_text_coverage_text,
                    analyzed_count=result.analyzed_count,
                )
                showcase_ref = self._db.collection(SHOWCASE_COLLECTION).document(result.cache_key)
                batch.set(showcase_ref, showcase_item.model_dump(mode="json"))

            batch.commit()
            return

        store = self._read_local_store()
        store["searches"][result.cache_key] = payload
        for paper in result.papers:
            paper_doc = paper.model_dump(mode="json")
            paper_doc["updated_at"] = result.updated_at
            store["papers"][paper.paper_id] = paper_doc
        if result.is_showcase and result.showcase_label:
            showcase_item = ShowcaseItem(
                cache_key=result.cache_key,
                label=result.showcase_label,
                tag=result.showcase_tag or "Showcase",
                mode=result.mode,
                depth=result.depth,
                original_query=result.original_query,
                english_query=result.english_query,
                detected_language=result.detected_language,
                verdict_summary_text=result.verdict_summary_text,
                full_text_coverage_text=result.full_text_coverage_text,
                analyzed_count=result.analyzed_count,
            )
            store["showcase_queries"][result.cache_key] = showcase_item.model_dump(mode="json")
        self._write_local_store(store)

    async def save_urdu_translation(
        self, cache_key: str, translation: UrduTranslationBundle
    ) -> None:
        """Persist Urdu translation bundle onto an existing cached search document."""
        await asyncio.to_thread(self._save_urdu_translation_sync, cache_key, translation)

    def _save_urdu_translation_sync(
        self, cache_key: str, translation: UrduTranslationBundle
    ) -> None:
        bundle_dict = translation.model_dump(mode="json")
        now = utc_now_iso()
        if self._db is not None:
            ref = self._db.collection(SEARCHES_COLLECTION).document(cache_key)
            if ref.get().exists:
                ref.update({"urdu_translation": bundle_dict, "updated_at": now})
            return

        store = self._read_local_store()
        if cache_key in store["searches"]:
            store["searches"][cache_key]["urdu_translation"] = bundle_dict
            store["searches"][cache_key]["updated_at"] = now
            self._write_local_store(store)

    async def list_showcases(self) -> List[ShowcaseItem]:
        """List all pre-seeded showcase queries for quick-select chips."""
        return await asyncio.to_thread(self._list_showcases_sync)

    def _list_showcases_sync(self) -> List[ShowcaseItem]:
        items: List[ShowcaseItem] = []
        if self._db is not None:
            docs = self._db.collection(SHOWCASE_COLLECTION).stream()
            for doc in docs:
                items.append(ShowcaseItem.model_validate(doc.to_dict()))
            return items

        store = self._read_local_store()
        for doc in store["showcase_queries"].values():
            items.append(ShowcaseItem.model_validate(doc))
        return items
