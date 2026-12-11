"""
link_pyqs.py - match every Prelims/Mains PYQ to the NCERT chapters that cover it.

Hybrid evidence per PYQ: dense cosine similarity (stored embeddings) + BM25 over NCERT chunks,
fused (RRF) and aggregated per chapter. The top 3 chapters are stored in table `pyq_links`
(`sim` = best chunk cosine; `confident` = sim >= config.LINK_MIN_SIM). Nothing is left orphaned:
a low-confidence PYQ still links to its nearest chapter so every question gets studied once.

    python link_pyqs.py        (also runs automatically at the end of ingest.py)
"""
from __future__ import annotations

import numpy as np

import config
from retriever import ChunkDB, get_collection, tokenize

TOP_CHUNKS = 15
RRF = 60


def _fetch_embeddings(coll, ids: list[str]) -> np.ndarray:
    """Chroma returns rows keyed by id (order not guaranteed) -> aligned, L2-normalised matrix."""
    pos = {i: k for k, i in enumerate(ids)}
    mat = np.zeros((len(ids), 384), dtype="float32")
    got = 0
    for s in range(0, len(ids), 500):
        part = ids[s:s + 500]
        r = coll.get(ids=part, include=["embeddings"])
        embs = np.asarray(r["embeddings"], dtype="float32")
        if mat.shape[1] != embs.shape[1]:
            mat = np.zeros((len(ids), embs.shape[1]), dtype="float32")
        for cid, e in zip(r["ids"], embs):
            mat[pos[cid]] = e
            got += 1
    if got < len(ids):
        print(f"[link] WARNING: {len(ids) - got} chunks have no stored vector")
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)


def run(db: ChunkDB | None = None, coll=None, verbose: bool = True) -> dict:
    from rank_bm25 import BM25Okapi
    db = db or ChunkDB()
    coll = coll or get_collection()
    nc = db.conn.execute("SELECT id, source_file, source_path, chapter, subject, subject_family, class_level, text "
                         "FROM chunks WHERE doc_type='ncert' AND is_content=1").fetchall()
    pq = db.conn.execute("SELECT id, doc_type, subject_family, text FROM chunks "
                         "WHERE doc_type IN ('prelims_pyq','mains_pyq')").fetchall()
    db.clear_links()
    if not nc or not pq:
        print("[link] nothing to link (need both NCERT and PYQ chunks)")
        return {}
    if verbose:
        print(f"[link] matching {len(pq)} PYQs against {len(nc)} NCERT chunks ...")
    n_emb = _fetch_embeddings(coll, [r["id"] for r in nc])
    p_emb = _fetch_embeddings(coll, [r["id"] for r in pq])
    fam = np.array([r["subject_family"] for r in nc])
    bm = BM25Okapi([tokenize(r["chapter"] + " " + r["text"]) for r in nc])
    chap_of = [(r["source_file"], r["chapter"]) for r in nc]
    chap_meta = {(r["source_file"], r["chapter"]): (r["source_path"], r["subject"], r["class_level"]) for r in nc}

    rows, conf, per_type = [], {"prelims_pyq": [0, 0], "mains_pyq": [0, 0]}, {}
    mask_cache: dict[tuple, np.ndarray] = {}
    for j, q in enumerate(pq):
        if q["doc_type"] == "prelims_pyq":
            allowed = tuple(sorted(config.RELATED_FAMILIES.get(q["subject_family"], [q["subject_family"]])))
        else:
            allowed = ("*",)
        if allowed not in mask_cache:
            mask_cache[allowed] = np.ones(len(nc), bool) if allowed == ("*",) else np.isin(fam, allowed)
        idx = np.where(mask_cache[allowed])[0]
        if not len(idx):
            idx = np.arange(len(nc))
        sims_all = n_emb @ p_emb[j]
        dense = idx[np.argsort(-sims_all[idx])[:TOP_CHUNKS]]
        sc = bm.get_scores(tokenize(q["text"][:700]))
        sparse = idx[np.argsort(-sc[idx])[:TOP_CHUNKS]]
        fused: dict[tuple, float] = {}
        best: dict[tuple, float] = {}
        for ranking in (dense, sparse):
            for r, ci in enumerate(ranking):
                ch = chap_of[ci]
                fused[ch] = fused.get(ch, 0.0) + 1.0 / (RRF + r + 1)
        for ci in idx[np.argsort(-sims_all[idx])[:60]]:      # best cosine per candidate chapter
            ch = chap_of[ci]
            if ch in fused:
                best[ch] = max(best.get(ch, 0.0), float(sims_all[ci]))
        ranked = sorted(fused, key=lambda c: (fused[c], best.get(c, 0.0)), reverse=True)[:3]
        for rank, ch in enumerate(ranked, 1):
            sp, subj, cl = chap_meta[ch]
            sim = best.get(ch, 0.0)
            ok = int(sim >= config.LINK_MIN_SIM)
            rows.append((q["id"], rank, ch[0], sp, ch[1], subj, cl, sim, fused[ch], ok))
            if rank == 1:
                conf[q["doc_type"]][0] += ok
                conf[q["doc_type"]][1] += 1
        if len(rows) >= 3000:
            db.save_links(rows)
            rows = []
    if rows:
        db.save_links(rows)
    summary = {k: dict(confident=v[0], total=v[1]) for k, v in conf.items()}
    if verbose:
        for k, v in summary.items():
            if v["total"]:
                print(f"[link] {k}: {v['confident']}/{v['total']} confidently matched "
                      f"({100 * v['confident'] // v['total']}%), the rest linked to their nearest chapter")
    return summary


if __name__ == "__main__":
    run()
