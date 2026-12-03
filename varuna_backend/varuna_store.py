"""
Varuna persistence: one tiny interface, two backends.

  * MemoryStore     -- default for local dev and tests.
  * FirestoreStore  -- used when VARUNA_STORE=firestore (Cloud Run). Uses Application
                       Default Credentials, so no key file is ever needed or committed.

Collections: roles, sos_events, sos_media, trips, positions, bulletins, audit, i18n.
Documents are plain JSON-able dicts. Lists are small (hackathon scale), so filtering
and ordering are done in Python, which keeps both backends behaviourally identical.
"""
from __future__ import annotations

import copy
import os
import threading
from typing import Any, Callable, Optional


class MemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, dict]] = {}
        self._lock = threading.RLock()

    def put(self, coll: str, doc_id: str, doc: dict) -> dict:
        with self._lock:
            self._data.setdefault(coll, {})[doc_id] = copy.deepcopy(doc)
        return doc

    def get(self, coll: str, doc_id: str) -> Optional[dict]:
        with self._lock:
            d = self._data.get(coll, {}).get(doc_id)
            return copy.deepcopy(d) if d is not None else None

    def update(self, coll: str, doc_id: str, patch: dict) -> Optional[dict]:
        with self._lock:
            d = self._data.get(coll, {}).get(doc_id)
            if d is None:
                return None
            d.update(copy.deepcopy(patch))
            return copy.deepcopy(d)

    def delete(self, coll: str, doc_id: str) -> bool:
        with self._lock:
            return self._data.get(coll, {}).pop(doc_id, None) is not None

    def list(self, coll: str, *, where: Callable[[dict], bool] | None = None,
             order_by: str | None = None, desc: bool = True, limit: int = 500) -> list[dict]:
        with self._lock:
            rows = [copy.deepcopy(v) for v in self._data.get(coll, {}).values()]
        if where:
            rows = [r for r in rows if where(r)]
        if order_by:
            rows.sort(key=lambda r: (r.get(order_by) is None, r.get(order_by) or 0), reverse=desc)
        return rows[:limit]

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class FirestoreStore:
    def __init__(self) -> None:
        import json
        from google.cloud import firestore  # lazy: only needed in production
        sa_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        if sa_json:
            from google.oauth2 import service_account
            info = json.loads(sa_json)
            creds = service_account.Credentials.from_service_account_info(info)
            project = os.getenv("GOOGLE_CLOUD_PROJECT") or info.get("project_id") or None
            self._db = firestore.Client(project=project, credentials=creds)
        else:
            self._db = firestore.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None)

    def put(self, coll: str, doc_id: str, doc: dict) -> dict:
        self._db.collection(coll).document(doc_id).set(doc)
        return doc

    def get(self, coll: str, doc_id: str) -> Optional[dict]:
        snap = self._db.collection(coll).document(doc_id).get()
        return snap.to_dict() if snap.exists else None

    def update(self, coll: str, doc_id: str, patch: dict) -> Optional[dict]:
        ref = self._db.collection(coll).document(doc_id)
        if not ref.get().exists:
            return None
        ref.update(patch)
        return ref.get().to_dict()

    def delete(self, coll: str, doc_id: str) -> bool:
        ref = self._db.collection(coll).document(doc_id)
        existed = ref.get().exists
        ref.delete()
        return existed

    def list(self, coll: str, *, where: Callable[[dict], bool] | None = None,
             order_by: str | None = None, desc: bool = True, limit: int = 500) -> list[dict]:
        rows = [s.to_dict() for s in self._db.collection(coll).limit(2000).stream()]
        if where:
            rows = [r for r in rows if where(r)]
        if order_by:
            rows.sort(key=lambda r: (r.get(order_by) is None, r.get(order_by) or 0), reverse=desc)
        return rows[:limit]

    def clear(self) -> None:  # pragma: no cover - never used against real Firestore
        raise RuntimeError("clear() is not supported on FirestoreStore")


_store: MemoryStore | FirestoreStore | None = None
_lock = threading.Lock()


def get_store():
    global _store
    with _lock:
        if _store is None:
            if os.getenv("VARUNA_STORE", "memory").strip().lower() == "firestore":
                _store = FirestoreStore()
            else:
                _store = MemoryStore()
        return _store


def reset_store_for_tests() -> MemoryStore:
    global _store
    with _lock:
        _store = MemoryStore()
        return _store
