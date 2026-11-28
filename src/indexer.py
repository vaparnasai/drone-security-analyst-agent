"""Hybrid index: SQLite for exact filters, Chroma for caption search.

SQLite (``data/frames.db``) stores the patrol table. Chroma
(``data/chroma_db``) stores the same captions for semantic search.

Embeddings default to a hashed bag-of-words (``EMBEDDING_BACKEND=simple``) so
1,000 frames index on CPU without downloading a model. Set
``EMBEDDING_BACKEND=minilm`` to use SentenceTransformer ``all-MiniLM-L6-v2``
through langchain-community's HuggingFace embeddings, on CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from src.telemetry import DRONE_ID

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "frames.db"
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "frames"
EMBED_DIM = 384
_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass
class FrameRecord:
    """One analyzed frame ready to store in both indexes."""

    frame_id: int
    timestamp: datetime
    zone: str
    altitude_m: float
    caption: str
    objects: list[str]
    vehicle_details: str | None
    activity: str
    alerts: list[dict] = field(default_factory=list)
    person_detected: bool = False
    drone_id: str = DRONE_ID
    lat: float = 0.0
    lon: float = 0.0
    battery_pct: float = 0.0
    motion_score: float | None = None


def default_data_paths() -> tuple[Path, Path]:
    return DEFAULT_DB_PATH, DEFAULT_CHROMA_PATH


def simple_embed(texts: list[str], dim: int = EMBED_DIM) -> list[list[float]]:
    """Hash each word into a fixed vector. Deterministic and offline."""

    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = _TOKEN.findall(text.lower())
        if not tokens:
            vectors[row, 0] = 1.0
            continue
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vectors[row, bucket] += sign
        phrase = hashlib.sha256(text.lower().encode("utf-8")).digest()
        vectors[row, int.from_bytes(phrase[:4], "little") % dim] += 0.5
        norm = float(np.linalg.norm(vectors[row]))
        if norm > 0:
            vectors[row] /= norm
    return vectors.tolist()


class HashEmbeddingFunction:
    """Chroma embedding function that never downloads a model.

    Query and index paths also pass vectors explicitly. The methods below match
    the hooks Chroma has required across recent releases.
    """

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def __call__(self, input):  # noqa: A002 - Chroma names this parameter input
        return simple_embed(list(input), self.dim)

    def embed_documents(self, input):  # noqa: A002
        return self.__call__(input)

    def embed_query(self, input):  # noqa: A002
        if isinstance(input, str):
            return simple_embed([input], self.dim)
        return simple_embed(list(input), self.dim)

    @staticmethod
    def name() -> str:
        return "simple-hash"

    def default_space(self) -> str:
        return "cosine"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> HashEmbeddingFunction:
        return HashEmbeddingFunction(dim=int(config.get("dim", EMBED_DIM)))

    @staticmethod
    def validate_config(config: dict) -> None:
        return None

    def is_legacy(self) -> bool:
        return False

    @staticmethod
    def supported_spaces() -> list[str]:
        return ["cosine", "l2", "ip"]


class FrameIndexer:
    """Store frames in SQLite and Chroma, and query both."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        chroma_path: str | Path | None = None,
        embedding_backend: str | None = None,
    ) -> None:
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.chroma_path = Path(chroma_path or DEFAULT_CHROMA_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        backend = (embedding_backend or os.getenv("EMBEDDING_BACKEND", "simple")).strip().lower()
        if backend not in {"simple", "minilm"}:
            raise ValueError("EMBEDDING_BACKEND must be 'simple' or 'minilm'.")
        self.embedding_backend = backend
        self._embedding_function = HashEmbeddingFunction()
        self._minilm = None
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30,
        )
        self._conn.row_factory = sqlite3.Row
        self._create_table()
        self._client = None
        self._collection = None
        self._open_chroma(reset=False)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self._release_chroma()

    def reset(self) -> None:
        """Delete every indexed frame from SQLite and Chroma."""

        self._conn.execute("DELETE FROM frames")
        self._conn.commit()
        self._open_chroma(reset=True)

    def index_frame(self, record: FrameRecord) -> None:
        self.index_many([record])

    def index_many(self, records: list[FrameRecord]) -> None:
        """Insert or replace a batch in one SQLite transaction and one Chroma upsert per chunk."""

        if not records:
            return
        rows = [self._sql_tuple(record) for record in records]
        with self._conn:
            self._conn.executemany(_INSERT_SQL, rows)
        chunk = 256
        for start in range(0, len(records), chunk):
            batch = records[start : start + chunk]
            documents = [_document(record) for record in batch]
            self._collection.upsert(
                ids=[str(record.frame_id) for record in batch],
                documents=documents,
                metadatas=[_chroma_metadata(record) for record in batch],
                embeddings=self._embed(documents),
            )

    def query_by_time(self, start: datetime | str, end: datetime | str) -> list[dict]:
        """Return frames whose timestamp is inside the inclusive range."""

        start_text = _iso(start)
        end_text = _iso(end)
        cursor = self._conn.execute(
            "SELECT * FROM frames WHERE timestamp >= ? AND timestamp <= ? "
            "ORDER BY timestamp, frame_id",
            (start_text, end_text),
        )
        return [self._row_to_dict(row) for row in cursor.fetchall()]

    def query_by_object(self, keyword: str) -> list[dict]:
        """Return frames whose objects, caption, vehicle, or activity contain ``keyword``."""

        pattern = _like_pattern(keyword)
        if pattern is None:
            return []
        cursor = self._conn.execute(
            f"SELECT * FROM frames WHERE {_OBJECT_CLAUSE} ORDER BY timestamp, frame_id",
            (pattern, pattern, pattern, pattern),
        )
        return [self._row_to_dict(row) for row in cursor.fetchall()]

    def query_by_zone(self, zone: str) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT * FROM frames WHERE zone = ? ORDER BY timestamp, frame_id",
            (zone,),
        )
        return [self._row_to_dict(row) for row in cursor.fetchall()]

    def count_entity_appearances(self, entity_keyword: str) -> int:
        """Count frames that mention the entity, not repeated tokens inside one frame."""

        pattern = _like_pattern(entity_keyword)
        if pattern is None:
            return 0
        cursor = self._conn.execute(
            f"SELECT COUNT(*) AS n FROM frames WHERE {_OBJECT_CLAUSE}",
            (pattern, pattern, pattern, pattern),
        )
        row = cursor.fetchone()
        return int(row["n"])

    def all_frames(self) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT * FROM frames ORDER BY timestamp, frame_id"
        )
        return [self._row_to_dict(row) for row in cursor.fetchall()]

    def all_alerts(self) -> list[dict]:
        alerts: list[dict] = []
        for row in self.all_frames():
            alerts.extend(row["alerts"])
        return alerts

    def count_frames(self) -> int:
        cursor = self._conn.execute("SELECT COUNT(*) AS n FROM frames")
        return int(cursor.fetchone()["n"])

    def semantic_search(self, query: str, k: int = 5) -> list[dict]:
        """Return the nearest stored captions. Each row includes ``distance``."""

        text = query.strip()
        if not text:
            return []
        count = int(self._collection.count())
        if count == 0:
            return []
        limit = max(1, min(int(k), 20, count))
        result = self._collection.query(
            query_embeddings=self._embed([text]),
            n_results=limit,
            include=["metadatas", "distances"],
        )
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []
        frame_ids = [int(meta["frame_id"]) for meta in metadatas if meta and "frame_id" in meta]
        by_id = {row["frame_id"]: row for row in self._fetch_ids(frame_ids)}
        ordered: list[dict] = []
        for meta, distance in zip(metadatas, distances):
            if not meta or "frame_id" not in meta:
                continue
            row = by_id.get(int(meta["frame_id"]))
            if row is None:
                continue
            found = dict(row)
            found["distance"] = float(distance)
            ordered.append(found)
        return ordered

    def _fetch_ids(self, frame_ids: list[int]) -> list[dict]:
        if not frame_ids:
            return []
        placeholders = ",".join("?" for _ in frame_ids)
        cursor = self._conn.execute(
            f"SELECT * FROM frames WHERE frame_id IN ({placeholders})",
            frame_ids,
        )
        return [self._row_to_dict(row) for row in cursor.fetchall()]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self.embedding_backend == "minilm":
            return self._embed_minilm(texts)
        return simple_embed(texts)

    def _embed_minilm(self, texts: list[str]) -> list[list[float]]:
        embedder = self._load_minilm()
        vectors = embedder.embed_documents(list(texts))
        return [[float(value) for value in vector] for vector in vectors]

    def _load_minilm(self):
        if self._minilm is None:
            # langchain-community wraps SentenceTransformer and keeps the model on CPU.
            from langchain_community.embeddings import HuggingFaceEmbeddings

            self._minilm = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._minilm

    def _create_table(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                caption TEXT NOT NULL,
                objects_json TEXT NOT NULL,
                vehicle_details TEXT,
                activity TEXT NOT NULL,
                alerts_json TEXT NOT NULL,
                person_detected INTEGER NOT NULL DEFAULT 0,
                drone_id TEXT NOT NULL,
                lat REAL,
                lon REAL,
                battery_pct REAL,
                motion_score REAL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone)"
        )
        self._conn.commit()

    def _open_chroma(self, reset: bool) -> None:
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
        import chromadb
        from chromadb.config import Settings

        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=str(self.chroma_path),
                settings=Settings(anonymized_telemetry=False),
            )
        if reset:
            try:
                self._client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def _release_chroma(self) -> None:
        self._collection = None
        self._client = None
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            return

    def _sql_tuple(self, record: FrameRecord) -> tuple:
        return (
            int(record.frame_id),
            _iso(record.timestamp),
            record.zone,
            float(record.altitude_m),
            record.caption.strip()[:500],
            json.dumps(list(record.objects)),
            record.vehicle_details,
            record.activity.strip()[:300],
            json.dumps(record.alerts),
            1 if record.person_detected else 0,
            record.drone_id,
            float(record.lat),
            float(record.lon),
            float(record.battery_pct),
            None if record.motion_score is None else float(record.motion_score),
        )

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        return {
            "frame_id": int(row["frame_id"]),
            "timestamp": row["timestamp"],
            "zone": row["zone"],
            "altitude_m": float(row["altitude_m"]),
            "caption": row["caption"],
            "objects": json.loads(row["objects_json"]),
            "vehicle_details": row["vehicle_details"],
            "activity": row["activity"],
            "alerts": json.loads(row["alerts_json"]),
            "person_detected": bool(row["person_detected"]),
            "drone_id": row["drone_id"],
            "lat": row["lat"],
            "lon": row["lon"],
            "battery_pct": row["battery_pct"],
            "motion_score": row["motion_score"],
        }


_OBJECT_CLAUSE = (
    "lower(objects_json) LIKE ? ESCAPE '\\' "
    "OR lower(caption) LIKE ? ESCAPE '\\' "
    "OR lower(coalesce(vehicle_details, '')) LIKE ? ESCAPE '\\' "
    "OR lower(activity) LIKE ? ESCAPE '\\'"
)

_INSERT_SQL = """
INSERT INTO frames (
    frame_id, timestamp, zone, altitude_m, caption, objects_json,
    vehicle_details, activity, alerts_json, person_detected,
    drone_id, lat, lon, battery_pct, motion_score
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(frame_id) DO UPDATE SET
    timestamp = excluded.timestamp,
    zone = excluded.zone,
    altitude_m = excluded.altitude_m,
    caption = excluded.caption,
    objects_json = excluded.objects_json,
    vehicle_details = excluded.vehicle_details,
    activity = excluded.activity,
    alerts_json = excluded.alerts_json,
    person_detected = excluded.person_detected,
    drone_id = excluded.drone_id,
    lat = excluded.lat,
    lon = excluded.lon,
    battery_pct = excluded.battery_pct,
    motion_score = excluded.motion_score
"""


def _document(record: FrameRecord) -> str:
    objects = ", ".join(record.objects) if record.objects else "none"
    vehicle = record.vehicle_details or "no vehicle"
    return (
        f"{record.caption}. Activity: {record.activity}. "
        f"Zone: {record.zone}. Objects: {objects}. Vehicle: {vehicle}."
    )


def _chroma_metadata(record: FrameRecord) -> dict:
    return {
        "frame_id": int(record.frame_id),
        "timestamp": _iso(record.timestamp),
        "zone": record.zone,
        "activity": record.activity[:200],
        "vehicle_details": record.vehicle_details or "",
        "person_detected": bool(record.person_detected),
        "altitude_m": float(record.altitude_m),
    }


def _iso(value: datetime | str) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    text = value.strip().replace(" ", "T")
    if len(text) == 16:
        text = text + ":00"
    try:
        parsed = datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError as exc:
        raise ValueError(
            f"Timestamp must look like 2026-11-28T12:00:00, got {value!r}."
        ) from exc
    return parsed.strftime("%Y-%m-%dT%H:%M:%S")


def _like_pattern(keyword: str) -> str | None:
    text = keyword.strip().lower()
    if not text:
        return None
    escaped = (
        text.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )
    return f"%{escaped}%"
