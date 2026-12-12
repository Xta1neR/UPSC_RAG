"""
retriever.py - chunk store (SQLite), Chroma vector store, and hybrid retrieval
(BM25 + dense, fused with Reciprocal Rank Fusion, optional cross-encoder rerank).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sqlite3
import sys
import threading
import types
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import config

try:
    import mmh3  # noqa: F401
except (ImportError, OSError):
    # Pure-Python fallback when Windows Application Control blocks mmh3's .pyd DLL
    # (fastembed's unused sparse.bm25 module imports mmh3 at package init time).
    _mmh3 = types.ModuleType("mmh3")
    _mmh3.hash = lambda k, seed=0, signed=True: int.from_bytes(
        hashlib.md5(f"{seed}:{k}".encode("utf-8", "ignore")).digest()[:4], "little", signed=signed
    )
    sys.modules["mmh3"] = _mmh3

_STOP = set("a an the of in on and or to is are was were be by for with as at from that this "
            "which it its their his her what how why".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def expand_query_tokens(text: str) -> list[str]:
    """Tokenize query and append UPSC acronym expansions for BM25 matching."""
    toks = tokenize(text)
    extra: list[str] = []
    for t in toks:
        exp = config.UPSC_ACRONYMS.get(t)
        if exp:
            extra.extend(tokenize(exp))
    return toks + extra


# --------------------------------------------------------------------------- embeddings

_fe = None

def get_embedder():
    """Load the FastEmbed ONNX model without importing Transformers."""
    global _fe
    if _fe is None:
        from fastembed import TextEmbedding
        _fe = TextEmbedding(
            model_name=config.EMBED_MODEL,
            cache_dir=str(config.EMBED_CACHE)
        )
    return _fe


def _normalize_embeddings(vectors):
    import numpy as np
    arr = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-12)
    return arr.tolist()


def embed_documents(texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = list(get_embedder().embed(list(texts)))
    return _normalize_embeddings(vectors)


def embed_query(query: str) -> list[float]:
    text = config.EMBED_QUERY_PREFIX + query
    vectors = list(get_embedder().embed([text]))
    return _normalize_embeddings(vectors)[0]


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(config.CHROMA_COLLECTION,
                                           metadata={"hnsw:space": "cosine"})


class NumpyVectors:
    """Brute-force cosine search over vectors.npz (exported from Chroma). ~10k x 384 floats: instant."""

    def __init__(self, path):
        import numpy as np
        z = np.load(str(path), allow_pickle=False)
        self.ids = [str(x) for x in z["ids"]]
        m = z["vecs"].astype("float32")
        self.mat = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        self.row = {cid: i for i, cid in enumerate(self.ids)}

    def search(self, qvec, allowed: set, n: int) -> list[str]:
        import numpy as np
        rows = np.array([self.row[i] for i in allowed if i in self.row], dtype=int)
        if not len(rows):
            return []
        sims = self.mat[rows] @ np.asarray(qvec, dtype="float32")
        top = np.argsort(-sims)[:n]
        return [self.ids[rows[j]] for j in top]


# --------------------------------------------------------------------------- citations
def format_cite(meta: dict) -> str:
    ps, pe = meta.get("page_start", "?"), meta.get("page_end", meta.get("page_start", "?"))
    pages = f"p. {ps}" if ps == pe else f"pp. {ps}-{pe}"
    return f"[{meta.get('source_file', '?')}, {pages}]"


@dataclass
class Hit:
    id: str
    text: str
    meta: dict
    score: float = 0.0

    @property
    def cite(self) -> str:
        return format_cite(self.meta)


# --------------------------------------------------------------------------- chunk store
class ChunkDB:
    """Plain SQLite mirror of every chunk: text + metadata. Source of truth for BM25
    and for ordered whole-chapter retrieval."""

    FILTER_COLS = {"doc_type", "subject", "subject_family", "class_level",
                   "source_file", "source_path", "chapter", "gs_paper"}

    def __init__(self, path=config.CORPUS_DB):
        self._path, self._tl = str(path), threading.local()
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS chunks(
            id TEXT PRIMARY KEY, text TEXT NOT NULL, meta TEXT NOT NULL,
            doc_type TEXT, subject TEXT, subject_family TEXT, class_level INTEGER,
            source_file TEXT, source_path TEXT, chapter TEXT,
            page_start INTEGER, page_end INTEGER, gs_paper INTEGER, chunk_index INTEGER,
            is_content INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS pyq_links(
            pyq_id TEXT, rank INTEGER, source_file TEXT, source_path TEXT, chapter TEXT, subject TEXT,
            class_level INTEGER, sim REAL, fused REAL, confident INTEGER, PRIMARY KEY(pyq_id, rank));
        CREATE INDEX IF NOT EXISTS ix_link_ch ON pyq_links(source_file, chapter);
        CREATE INDEX IF NOT EXISTS ix_src ON chunks(source_path);
        CREATE INDEX IF NOT EXISTS ix_dt ON chunks(doc_type, subject_family);
        """)
        try:                                  # databases created before this column existed
            self.conn.execute("ALTER TABLE chunks ADD COLUMN is_content INTEGER DEFAULT 1")
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

    @property
    def conn(self):
        """One SQLite connection per thread (the web server is multi-threaded)."""
        c = getattr(self._tl, "c", None)
        if c is None:
            c = sqlite3.connect(self._path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            self._tl.c = c
        return c

    def add_many(self, chunks: list[dict]) -> None:
        rows = []
        for c in chunks:
            m = c["meta"]
            rows.append((c["id"], c["text"], json.dumps(m, ensure_ascii=False), m["doc_type"],
                         m["subject"], m["subject_family"], int(m.get("class_level", 0)),
                         m["source_file"], m["source_path"], m["chapter_or_topic"],
                         int(m["page_start"]), int(m["page_end"]), int(m.get("gs_paper", 0)),
                         int(m.get("chunk_index", 0)), int(m.get("is_content", 1))))
        self.conn.executemany("INSERT OR REPLACE INTO chunks(id,text,meta,doc_type,subject,subject_family,class_level,"
                              "source_file,source_path,chapter,page_start,page_end,gs_paper,chunk_index,is_content) "
                              "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        self.conn.commit()

    def delete_source(self, source_path: str) -> list[str]:
        ids = [r["id"] for r in self.conn.execute("SELECT id FROM chunks WHERE source_path=?", (source_path,))]
        self.conn.execute("DELETE FROM chunks WHERE source_path=?", (source_path,))
        self.conn.commit()
        return ids

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def sources(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT source_path FROM chunks")]

    @staticmethod
    def _row_to_hit(r) -> Hit:
        return Hit(id=r["id"], text=r["text"], meta=json.loads(r["meta"]))

    def get(self, ids: Iterable[str]) -> dict[str, Hit]:
        ids = list(ids)
        out: dict[str, Hit] = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = f"SELECT * FROM chunks WHERE id IN ({','.join('?' * len(part))})"
            for r in self.conn.execute(q, part):
                out[r["id"]] = self._row_to_hit(r)
        return out

    def select(self, filters: dict | None = None, order="source_path, page_start, chunk_index",
               limit: int | None = None) -> list[Hit]:
        sql, params = "SELECT * FROM chunks", []
        conds = []
        for k, v in (filters or {}).items():
            if k not in self.FILTER_COLS or v is None:
                continue
            if isinstance(v, (list, tuple, set)):
                conds.append(f"{k} IN ({','.join('?' * len(v))})")
                params += list(v)
            else:
                conds.append(f"{k}=?")
                params.append(v)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += f" ORDER BY {order}" + (f" LIMIT {int(limit)}" if limit else "")
        return [self._row_to_hit(r) for r in self.conn.execute(sql, params)]

    def list_chapters(self, subject_family: str | None = None, subject: str | None = None,
                      class_level: int | None = None) -> list[dict]:
        sql = ("SELECT subject, subject_family, class_level, source_file, source_path, chapter, "
               "MIN(page_start) ps, MAX(page_end) pe, COUNT(*) n, MIN(id) first_id "
               "FROM chunks WHERE doc_type='ncert' AND is_content=1")
        params: list = []
        for col, val in (("subject_family", subject_family), ("subject", subject), ("class_level", class_level)):
            if val not in (None, "", 0):
                sql += f" AND {col}=?"
                params.append(val)
        sql += " GROUP BY source_path, chapter ORDER BY class_level, source_path, ps"
        return [dict(r) for r in self.conn.execute(sql, params)]

    def clear_links(self):
        self.conn.execute("DELETE FROM pyq_links")
        self.conn.commit()

    def save_links(self, rows: list[tuple]):
        self.conn.executemany("INSERT OR REPLACE INTO pyq_links VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
        self.conn.commit()

    def linked_ids(self, items: list[tuple[str, str]], doc_type: str, max_rank: int = 2) -> list[str]:
        """PYQ chunk ids linked to the given (source_file, chapter) pairs, best similarity first."""
        out: list[tuple[float, str]] = []
        for sf, ch in items:
            q = ("SELECT l.pyq_id, l.sim FROM pyq_links l JOIN chunks c ON c.id=l.pyq_id "
                 "WHERE l.source_file=? AND l.chapter=? AND l.rank<=? AND c.doc_type=? ORDER BY l.rank, l.sim DESC")
            out += [(r["sim"], r["pyq_id"]) for r in self.conn.execute(q, (sf, ch, max_rank, doc_type))]
        seen, ids = set(), []
        for _, i in sorted(out, reverse=True):
            if i not in seen:
                seen.add(i)
                ids.append(i)
        return ids

    def stats(self) -> list[tuple]:
        return [tuple(r) for r in self.conn.execute(
            "SELECT doc_type, subject, COUNT(*), COUNT(DISTINCT source_file) FROM chunks "
            "GROUP BY doc_type, subject ORDER BY doc_type, subject")]


# --------------------------------------------------------------------------- hybrid retriever
class HybridRetriever:
    def __init__(self):
        self.db = ChunkDB()
        self._coll = None
        self._bm25 = None
        self._loaded_count = -1
        self._rows: list[tuple] = []   # (id, doc_type, subject, family, class_level, source_file, chapter)
        self._reranker = None
        self._rerank_failed = False
        self._lock = threading.RLock()
        self._nv = None

    # -- index loading ---------------------------------------------------------
    def _ensure(self):
        with self._lock:
            self._ensure_locked()

    def _ensure_locked(self):
        n = self.db.count()
        if n == self._loaded_count:
            return
        from rank_bm25 import BM25Okapi
        cur = self.db.conn.execute(
            "SELECT id, text, doc_type, subject, subject_family, class_level, source_file, chapter FROM chunks")
        self._rows, corpus = [], []
        for r in cur:
            self._rows.append((r["id"], r["doc_type"], r["subject"], r["subject_family"],
                               r["class_level"], r["source_file"], r["chapter"]))
            corpus.append(tokenize(r["chapter"] + " " + r["text"]))
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._loaded_count = n

    @property
    def coll(self):
        if self._coll is None:
            self._coll = get_collection()
        return self._coll

    # -- search ---------------------------------------------------------------
    @staticmethod
    def _as_set(v):
        if v is None or v == "":
            return None
        return set(v) if isinstance(v, (list, tuple, set)) else {v}

    def search(self, query: str, k: int = 8, *, doc_type=None, subject=None, subject_family=None,
               class_level=None, source_file=None, chapter_contains: str | None = None,
               exclude_ids: Iterable[str] | None = None, rerank: bool | None = None) -> list[Hit]:
        self._ensure()
        if not self._rows or not query.strip():
            return []
        f_dt, f_sub, f_fam = self._as_set(doc_type), self._as_set(subject), self._as_set(subject_family)
        f_cl = self._as_set(class_level and int(class_level))
        f_sf = self._as_set(source_file)
        excl = set(exclude_ids or [])
        cc = chapter_contains.lower() if chapter_contains else None

        idx = []
        for i, (cid, dt, sub, fam, cl, sf, chap) in enumerate(self._rows):
            if cid in excl:
                continue
            if f_dt and dt not in f_dt: continue
            if f_sub and sub not in f_sub: continue
            if f_fam and fam not in f_fam: continue
            if f_cl and cl not in f_cl: continue
            if f_sf and sf not in f_sf: continue
            if cc and cc not in chap.lower(): continue
            idx.append(i)
        if not idx:
            return []
        pool = max(k * config.CANDIDATE_MULT, 20)

        # sparse
        scores = self._bm25.get_scores(expand_query_tokens(query))
        bm_rank = [i for i in sorted(idx, key=lambda i: scores[i], reverse=True)[:pool] if scores[i] > 0]
        bm_ids = [self._rows[i][0] for i in bm_rank]

        # dense (Chroma `where` is only a pre-filter; `allowed` enforces everything)
        allowed = {self._rows[i][0] for i in idx}
        where = self._chroma_where(f_dt, f_sub, f_fam, f_cl, f_sf)
        dense_ids: list[str] = []
        try:
            if config.VECTOR_BACKEND == "numpy":
                if self._nv is None and config.VECTORS_FILE.exists():
                    self._nv = NumpyVectors(config.VECTORS_FILE)
                if self._nv is not None:
                    dense_ids = self._nv.search(embed_query(query), allowed, pool)
                total = 0
            else:
                total = self.coll.count()
            if total:
                n_res = min(total, pool * (3 if (cc or excl) else 1))
                kw = dict(query_embeddings=[embed_query(query)], n_results=n_res)
                if where:
                    kw["where"] = where
                res = self.coll.query(**kw)
                dense_ids = [d for d in res["ids"][0] if d in allowed][:pool]
        except Exception as e:  # keep BM25 usable if vectors are missing
            print(f"[retriever] dense search failed ({e}); using BM25 only")

        # reciprocal rank fusion
        fused: dict[str, float] = {}
        for ranking in (bm_ids, dense_ids):
            for r, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + r + 1)
        ordered = sorted(fused, key=fused.get, reverse=True)[:pool]
        hits_by_id = self.db.get(ordered)
        hits = []
        for cid in ordered:
            h = hits_by_id.get(cid)
            if h:
                h.score = fused[cid]
                hits.append(h)

        if (config.USE_RERANKER if rerank is None else rerank) and len(hits) > 1:
            hits = self._rerank(query, hits)
        return hits[:k]

    @staticmethod
    def _chroma_where(dt, sub, fam, cl, sf):
        conds = []
        for key, vals in (("doc_type", dt), ("subject", sub), ("subject_family", fam),
                          ("class_level", cl), ("source_file", sf)):
            if vals:
                conds.append({key: next(iter(vals))} if len(vals) == 1 else {key: {"$in": list(vals)}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if self._rerank_failed:
            return hits
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(config.RERANK_MODEL)
            sc = self._reranker.predict([(query, h.text[:1500]) for h in hits])
            for h, s in zip(hits, sc):
                h.score = float(s)
            return sorted(hits, key=lambda h: h.score, reverse=True)
        except Exception as e:
            print(f"[retriever] reranker unavailable ({e}); continuing without it")
            self._rerank_failed = True
            return hits

    def linked_pyqs(self, items: list[tuple[str, str]], doc_type: str, exclude_ids=None, max_rank: int = 2,
                    limit: int | None = None) -> list[Hit]:
        """PYQs that were matched to these NCERT chapters at index time (see link_pyqs.py)."""
        excl = set(exclude_ids or [])
        ids = [i for i in self.db.linked_ids(items, doc_type, max_rank) if i not in excl]
        hits = self.db.get(ids[:limit] if limit else ids)
        return [hits[i] for i in ids if i in hits]

    # -- chapters --------------------------------------------------------------
    def find_chapters(self, subject: str | None, class_level: int | None, query: str) -> list[dict]:
        """Rank NCERT chapters for (subject, class, free-text or 1-based index)."""
        fam = None
        if subject:
            _, fam = config.canonical_subject(subject)
            fam = None if fam == "Unknown" else fam
        chapters = self.db.list_chapters(subject_family=fam, class_level=class_level)
        if query.strip().isdigit():
            i = int(query) - 1
            return [chapters[i]] if 0 <= i < len(chapters) else []
        q = query.lower().strip()
        scored = []
        for c in chapters:
            name = c["chapter"].lower()
            s = difflib.SequenceMatcher(None, q, name).ratio()
            if q and q in name:
                s += 1.0
            s += 0.15 * len(set(tokenize(q)) & set(tokenize(name)))
            scored.append((s, c))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [c for s, c in scored if s > 0.25][:8]

    def get_chapter_chunks(self, source_path: str, chapter: str) -> list[Hit]:
        hits = self.db.select({"source_path": source_path, "chapter": chapter})
        return hits
