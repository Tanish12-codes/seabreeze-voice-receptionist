"""Hybrid search over the hotel FAQ.

FAISS finds passages with a similar meaning, BM25 finds passages with the same words,
and reciprocal rank fusion (RRF) merges the two rankings.
"""
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from config import settings
from db.database import connect

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
MIN_SIMILARITY = 0.30  # below this, and with no strong keyword hit, we say we don't know

STOPWORDS = set("""a an and any are at be by can do does for from have hotel how i in is it me my of on or our
resort seabreeze the there to we what when where which with you your""".split())


@dataclass
class Chunk:
    section: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("wi-fi", "wifi").replace("check-", "check")
    text = re.sub(r"\bcheck (in|out)\b", r"check\1", text)
    words = [w for w in re.findall(r"[a-z0-9]+", text) if w not in STOPWORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def load_chunks(faq_path: Path, db_path: Path | str | None = None) -> list[Chunk]:
    """One chunk per '###' section, plus one for room rates read from the database,
    so prices have a single source of truth."""
    chunks = []
    for section in re.split(r"^## ", faq_path.read_text(encoding="utf-8"), flags=re.M)[1:]:
        heading, *entries = re.split(r"^### ", section, flags=re.M)
        for entry in entries:
            title, _, body = entry.partition("\n")
            chunks.append(Chunk(heading.strip(), title.strip(), " ".join(body.split())))
    if db_path:
        with connect(db_path) as conn:
            rooms = conn.execute("SELECT * FROM room_types ORDER BY price").fetchall()
        chunks.append(Chunk("Rooms", "Room types and rates", " ".join(
            f"{r['name']}: {r['price']:,} rupees per night plus 12% GST, up to {r['max_guests']} guests. "
            f"{r['description']}." for r in rooms)))
    return chunks


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge rankings: each list gives an item 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


def _load_model():
    from sentence_transformers import SentenceTransformer
    try:  # skip the network once the model has been downloaded
        return SentenceTransformer(EMBED_MODEL, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(EMBED_MODEL, device="cpu")


class HybridIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._model = _load_model()
        vectors = self._embed([f"{c.section}: {c.title}. {c.text}" for c in chunks])
        self._faiss = faiss.IndexFlatIP(vectors.shape[1])  # normalised, so this is cosine similarity
        self._faiss.add(vectors)
        # Titles are repeated because a title match is a strong signal in a small FAQ.
        self._bm25 = BM25Okapi([tokenize(f"{c.section} {c.title} {c.title} {c.text}") for c in chunks])
        self._title_words = [set(tokenize(c.title)) for c in chunks]

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")

    def rank(self, query: str, pool: int = 8) -> tuple[list[int], list[int], float]:
        """Chunk numbers by meaning, by keywords, and the best cosine similarity."""
        similarity, ids = self._faiss.search(self._embed([query]), pool)
        scores = self._bm25.get_scores(tokenize(query))
        sparse = [int(i) for i in np.argsort(-scores, kind="stable")[:pool] if scores[i] > 0]
        return [int(i) for i in ids[0] if i >= 0], sparse, float(similarity[0][0])

    def search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        query = query.strip()[:300]
        if not query:
            return {"ok": True, "found": False, "results": []}
        dense, sparse, similarity = self.rank(query)
        title_hit = any(self._title_words[i] & set(tokenize(query)) for i in sparse[:1])
        if similarity < MIN_SIMILARITY and not title_hit:
            return {"ok": True, "found": False, "results": [],
                    "note": "Nothing about this in the hotel information. Say so and offer transfer_to_human."}
        return {"ok": True, "found": True, "results": [
            {"title": self.chunks[i].title, "text": self.chunks[i].text} for i in rrf([dense, sparse])[:top_k]]}


_index: HybridIndex | None = None
_lock = threading.Lock()


def get_index(db_path: Path | str | None = None) -> HybridIndex:
    """The shared index, built once per process."""
    global _index
    with _lock:
        if _index is None:
            _index = HybridIndex(load_chunks(settings.faq_path, db_path or settings.db_path))
        return _index
