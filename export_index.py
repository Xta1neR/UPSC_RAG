"""
export_index.py - run on your LAPTOP after ingest. Packs the search index for the cloud:
    python export_index.py     ->  deploy_bundle.zip  (corpus.sqlite + vectors.npz)
"""
import sqlite3
import zipfile
from pathlib import Path

import numpy as np

import config


def main():
    import sys
    from audit_index import audit
    rep = audit()
    if rep.fails and "--force" not in sys.argv:
        print("\n".join(l for l in rep.lines if "FAIL" in l))
        raise SystemExit("\nIndex audit has failures - fix them (python audit_index.py) or pass --force.")
    print(f"Audit: {rep.fails} failures, {rep.warns} warnings")
    from retriever import ChunkDB, get_collection
    db = ChunkDB()
    n_db = db.count()
    if n_db == 0:
        raise SystemExit("Nothing indexed yet - run ingest.py first.")
    coll = get_collection()
    n = coll.count()
    print(f"corpus.sqlite: {n_db} chunks | Chroma vectors: {n}")
    ids, vecs = [], []
    for off in range(0, n, 1000):
        r = coll.get(limit=1000, offset=off, include=["embeddings"])
        ids += r["ids"]
        vecs.append(np.asarray(r["embeddings"], dtype="float32"))
    mat = np.vstack(vecs)
    missing = set(h for h in (row[0] for row in db.conn.execute("SELECT id FROM chunks"))) - set(ids)
    if missing:
        print(f"WARNING: {len(missing)} chunks have no vector (re-run ingest --reindex?)")
    np.savez_compressed(config.VECTORS_FILE, ids=np.array(ids), vecs=mat.astype("float16"))

    clean = config.DATA_DIR / "corpus_export.sqlite"          # single-file copy (no WAL leftovers)
    clean.unlink(missing_ok=True)
    src = sqlite3.connect(str(config.CORPUS_DB))
    dst = sqlite3.connect(str(clean))
    src.backup(dst)
    dst.close(); src.close()

    out = Path("deploy_bundle.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(clean, "corpus.sqlite")
        z.write(config.VECTORS_FILE, "vectors.npz")
    clean.unlink(missing_ok=True)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB). Next: python deploy_upload.py https://YOUR-APP.fly.dev {out}")


if __name__ == "__main__":
    main()
