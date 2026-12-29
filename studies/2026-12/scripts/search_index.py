"""BM25, embeddings, and the two combined, over whole documents.

python search_index.py score wixqa     # one search per real question, all three methods
python search_index.py serve wixqa     # the search endpoint for the agent-with-an-index runs
"""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from common import (
    PORTS,
    RESULTS,
    WORK,
    exclusive_run,
    load_docs,
    real_questions,
    recall_at_5,
    save_rows,
    study_id,
)

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_WORDS, OVERLAP_WORDS = 220, 40
STOP = set(
    "a an and are as at be but by can do does for from has have how i if in into is it its me my "
    "of on or our so that the their them then there these they this to was we were what when where "
    "which who why will with you your".split()
)
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    """The title counts twice. k1 and b are the common defaults and were never tuned here."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.vocab: dict[str, int] = {}
        rows, cols, counts = [], [], []
        length = np.zeros(len(texts))
        for i, text in enumerate(texts):
            seen: dict[str, int] = {}
            for word in tokens(text):
                seen[word] = seen.get(word, 0) + 1
            length[i] = sum(seen.values())
            for word, n in seen.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(word, len(self.vocab)))
                counts.append(n)
        rows, cols, counts = np.array(rows), np.array(cols), np.array(counts, float)
        df = np.bincount(cols, minlength=len(self.vocab))
        idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length[rows] / length.mean())
        weights = idf[cols] * counts * (k1 + 1) / (counts + norm)
        shape = (len(texts), len(self.vocab))
        self.matrix = sp.csr_matrix((weights, (rows, cols)), shape=shape).tocsc()

    def scores(self, query: str) -> np.ndarray:
        cols = [self.vocab[w] for w in set(tokens(query)) if w in self.vocab]
        if not cols:
            return np.zeros(self.matrix.shape[0])
        return np.asarray(self.matrix[:, cols].sum(axis=1)).ravel()


def chunks(doc: dict) -> list[str]:
    words = doc["text"].split()
    starts = range(0, max(len(words) - OVERLAP_WORDS, 1), CHUNK_WORDS - OVERLAP_WORDS)
    return [doc["title"] + "\n" + " ".join(words[i : i + CHUNK_WORDS]) for i in starts]


class Index:
    def __init__(self, corpus: str):
        from sentence_transformers import SentenceTransformer

        self.docs = load_docs(corpus)
        self.ids = [d["id"] for d in self.docs]
        self.bm25 = BM25([f"{d['title']} {d['title']} {d['text']}" for d in self.docs])
        self.model = SentenceTransformer(MODEL, revision=REVISION)
        texts, owner = [], []
        for i, doc in enumerate(self.docs):
            for chunk in chunks(doc):
                texts.append(chunk)
                owner.append(i)
        self.owner = np.array(owner)
        self.vectors = self._embed(texts)

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed once per text. The cache key is the text, so a changed corpus never reads stale."""
        digest = hashlib.sha256("\0".join([MODEL, REVISION, *texts]).encode()).hexdigest()[:16]
        cache = WORK / f"vectors-{digest}.npy"
        if cache.exists():
            try:
                return np.load(cache)
            except (EOFError, ValueError):
                # A cache from an older runner may have stopped during a write.
                pass
        start = time.time()
        vectors = self.model.encode(texts, batch_size=64, normalize_embeddings=True)
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            staged = Path(folder) / cache.name
            np.save(staged, vectors)
            staged.replace(cache)
        print(f"embedded {len(texts)} chunks in {time.time() - start:.0f}s", flush=True)
        return vectors

    def search(self, query: str, k: int = 50) -> dict[str, list[int]]:
        lexical = np.argsort(-self.bm25.scores(query), kind="stable")[:k]
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        best = np.full(len(self.docs), -1.0)
        np.maximum.at(best, self.owner, self.vectors @ q)
        dense = np.argsort(-best, kind="stable")[:k]
        fused: dict[int, float] = {}
        for ranking in (lexical, dense):
            for position, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (61 + position)
        both = sorted(fused, key=lambda i: -fused[i])[:k]
        return {"bm25": lexical.tolist(), "dense": dense.tolist(), "hybrid": both}


def score(corpus: str) -> None:
    index = Index(corpus)
    identity = study_id(corpus, index.docs)
    rows = []
    for q in real_questions(corpus).values():
        found = {m: [index.ids[i] for i in r[:5]] for m, r in index.search(q["question"]).items()}
        recall = {m: recall_at_5(q["needed"], ids) for m, ids in found.items()}
        rows.append({"id": q["id"], "found": found, "recall5": recall, "study_id": identity})
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"one-search-{corpus}.jsonl"
    save_rows(out, rows)
    for method in ("bm25", "dense", "hybrid"):
        print(corpus, method, len(rows), round(np.mean([r["recall5"][method] for r in rows]), 4))


def serve(corpus: str) -> None:
    index = Index(corpus)
    identity = study_id(corpus, index.docs)

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def do_POST(self):  # noqa: N802 - HTTP handler dispatches by verb
            if self.path != f"/search/{identity}":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= 16_384:
                    raise ValueError("invalid query length")
                query = self.rfile.read(size).decode()
            except ValueError:
                self.send_error(400)
                return
            hits = index.search(query)["hybrid"][:10]
            lines = []
            for position, i in enumerate(hits, 1):
                doc = index.docs[i]
                snippet = " ".join(doc["text"].split()[:45])
                lines.append(f"{position}. docs/{doc['id']}.md\n   {doc['title']}\n   {snippet}")
            body = "\n".join(lines).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", PORTS[corpus]), Handler) as server:
        print("ready", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    if sys.argv[1] == "score":
        with exclusive_run():
            score(sys.argv[2])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit("Expected score or serve")
