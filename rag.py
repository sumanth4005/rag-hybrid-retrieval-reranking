"""A small, inspectable RAG pipeline: chunking -> hybrid retrieval -> reranking -> grounded answer.

Every stage is swappable:
- Chunker:   fixed-size word windows with overlap, or sentence windows.
- Retriever: BM25 (sparse), dense embeddings, or hybrid with Reciprocal Rank Fusion.
- Embedder:  any object with .fit(texts) and .encode(texts) -> np.ndarray. The default is
             LSA (TF-IDF + truncated SVD) so the repo runs offline; a sentence-transformers
             model can be dropped in with the same interface.
- Reranker:  re-scores the top candidates with query-term coverage, phrase matches and
             dense similarity (a cross-encoder can be plugged in the same way).
- Generator: any callable prompt -> str. Output must be JSON with an answer and citations,
             and citations are validated against the retrieved chunks.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or of to in on for with is are be by at from as it this that do does i my me can how what when "
           "who will if per any up into than more".split())


def tokens(text: str) -> list[str]:
    text = text.lower().replace("401(k)", "401k")
    return [t for t in TOKEN.findall(text) if t not in STOP]


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str


# ---------------------------------------------------------------- chunking
def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]


def chunk_fixed(docs: list[dict], size: int = 40, overlap: int = 10) -> list[Chunk]:
    out = []
    for d in docs:
        w = d["text"].split()
        step = max(1, size - overlap)
        for i, start in enumerate(range(0, max(1, len(w) - overlap), step)):
            out.append(Chunk(f"{d['id']}#{i}", d["id"], " ".join(w[start:start + size])))
    return out


def chunk_sentences(docs: list[dict], window: int = 2) -> list[Chunk]:
    """Sliding window of `window` sentences, prefixed with the section title for context."""
    out = []
    for d in docs:
        sents = split_sentences(d["text"])
        title, body = sents[0], sents[1:] or sents
        for i in range(0, len(body), max(1, window - 1)):
            out.append(Chunk(f"{d['id']}#{i}", d["id"], title + " " + " ".join(body[i:i + window])))
            if i + window >= len(body):
                break
    return out


# ---------------------------------------------------------------- embeddings
class Embedder(Protocol):
    def fit(self, texts: list[str]) -> "Embedder": ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class LSAEmbedder:
    """Offline dense embeddings: TF-IDF (word + char n-grams) reduced with truncated SVD."""

    def __init__(self, dim: int = 64, seed: int = 0):
        self.dim, self.seed = dim, seed

    def fit(self, texts):
        self.word = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        from scipy.sparse import hstack
        X = hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        k = min(self.dim, X.shape[0] - 1, X.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(X)
        self._hstack = hstack
        return self

    def encode(self, texts):
        X = self._hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()
        return normalize(self.svd.transform(X))


# ---------------------------------------------------------------- retrieval
class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokens(c.text) for c in chunks])

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        s = self.bm25.get_scores(tokens(query))
        idx = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in idx]


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.emb = (embedder or LSAEmbedder()).fit([c.text for c in chunks])
        self.M = self.emb.encode([c.text for c in chunks])

    def search(self, query: str, k: int = 10):
        s = self.M @ self.emb.encode([query])[0]
        idx = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in idx]


class HybridRetriever:
    """Reciprocal Rank Fusion of BM25 and dense rankings (k=60, Cormack et al. 2009)."""

    def __init__(self, chunks, embedder=None, rrf_k: int = 60):
        self.sparse, self.dense, self.rrf_k = BM25Retriever(chunks), DenseRetriever(chunks, embedder), rrf_k

    def search(self, query: str, k: int = 10):
        fused: dict[str, float] = {}
        by_id = {}
        for ranking in (self.sparse.search(query, 50), self.dense.search(query, 50)):
            for rank, (c, _) in enumerate(ranking):
                fused[c.id] = fused.get(c.id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[c.id] = c
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [(by_id[i], s) for i, s in top]


# ---------------------------------------------------------------- reranking
class FeatureReranker:
    """Re-scores candidates with signals a first-stage retriever ignores:
    IDF-weighted share of query terms covered, query bigrams found in the chunk, and
    dense similarity. Weights are fixed, not tuned on the evaluation questions."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, weights=(1.0, 0.5, 1.0)):
        docs = [set(tokens(c.text)) for c in chunks]
        n = len(docs)
        vocab = set().union(*docs)
        self.idf = {t: math.log((n + 1) / (1 + sum(t in d for d in docs))) + 1 for t in vocab}
        self.emb = (embedder or LSAEmbedder()).fit([c.text for c in chunks])
        self.w = weights

    def rerank(self, query: str, candidates: list[tuple[Chunk, float]], k: int = 5):
        q = tokens(query)
        qset = set(q)
        bigrams = {f"{a} {b}" for a, b in zip(q, q[1:])}
        total = sum(self.idf.get(t, 1.0) for t in qset) or 1.0
        qv = self.emb.encode([query])[0]
        cv = self.emb.encode([c.text for c, _ in candidates]) if candidates else np.zeros((0, 1))
        scored = []
        for (c, _), v in zip(candidates, cv):
            ct = tokens(c.text)
            cover = sum(self.idf.get(t, 1.0) for t in qset & set(ct)) / total
            cb = {f"{a} {b}" for a, b in zip(ct, ct[1:])}
            phrase = len(bigrams & cb) / (len(bigrams) or 1)
            s = self.w[0] * cover + self.w[1] * phrase + self.w[2] * float(v @ qv)
            scored.append((c, s))
        return sorted(scored, key=lambda x: -x[1])[:k]


# ---------------------------------------------------------------- generation
PROMPT = """Answer the question using ONLY the numbered sources. If they don't contain the answer, say so.
Return JSON: {{"answer": "...", "citations": [source numbers], "answerable": true|false}}

Question: {question}

Sources:
{sources}"""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    src = "\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
    return PROMPT.format(question=question, sources=src)


def extractive_llm(prompt: str) -> str:
    """Offline stand-in for an LLM: returns the source sentence with the most question-term overlap.
    Replace with a real model call; the output contract and validation stay the same."""
    q = set(tokens(prompt.split("Question:")[1].split("Sources:")[0]))
    best, cite, score, top_overlap = "", None, 0.0, 0.0
    for line in prompt.split("Sources:")[1].strip().splitlines():
        m = re.match(r"\[(\d+)\] (.*)", line)
        if not m:
            continue
        n = int(m.group(1))
        for s in split_sentences(m.group(2))[1:] or split_sentences(m.group(2)):
            ov = len(q & set(tokens(s))) / (len(q) or 1)
            sc = ov + 0.25 / n  # trust higher-ranked sources more
            if sc > score:
                best, cite, score, top_overlap = s, n, sc, ov
    if top_overlap < 0.25:
        return json.dumps({"answer": "The handbook sources don't cover this.", "citations": [], "answerable": False})
    return json.dumps({"answer": best, "citations": [cite], "answerable": True})


def answer(question: str, chunks: list[Chunk], llm: Callable[[str], str] = extractive_llm) -> dict:
    raw = llm(build_prompt(question, chunks))
    data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    cites = [c for c in data.get("citations", []) if isinstance(c, int) and 1 <= c <= len(chunks)]
    if data.get("answerable") and not cites:
        data = {"answer": "I couldn't find a supported answer.", "citations": [], "answerable": False}
    data["sources"] = [chunks[c - 1].id for c in cites]
    return data


class Pipeline:
    def __init__(self, docs, chunker="sentence", retriever="dense", rerank=False, embedder_factory=LSAEmbedder):
        self.chunks = chunk_sentences(docs) if chunker == "sentence" else chunk_fixed(docs)
        if retriever == "bm25":
            self.retriever = BM25Retriever(self.chunks)
        elif retriever == "dense":
            self.retriever = DenseRetriever(self.chunks, embedder_factory())
        else:
            self.retriever = HybridRetriever(self.chunks, embedder_factory())
        self.reranker = FeatureReranker(self.chunks, embedder_factory()) if rerank else None

    def retrieve(self, q: str, k: int = 5):
        cands = self.retriever.search(q, 20 if self.reranker else k)
        return self.reranker.rerank(q, cands, k) if self.reranker else cands[:k]

    def ask(self, q: str, k: int = 3, llm: Callable[[str], str] = extractive_llm) -> dict:
        return answer(q, [c for c, _ in self.retrieve(q, k)], llm)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Ask the handbook")
    ap.add_argument("questions", nargs="*", default=["How many PTO days do I get per month?",
                                                     "What is the 401k match?", "Who is the CEO?"])
    ap.add_argument("--llm", choices=["extractive", "gemini", "openai"], default="extractive",
                    help="generator: offline extractive stand-in, or a real model (needs an API key)")
    args = ap.parse_args()
    llm = extractive_llm
    if args.llm != "extractive":
        from llm_providers import from_env
        llm = from_env(args.llm)
    p = Pipeline(json.load(open("data/handbook.json")))
    for q in args.questions:
        print(q, "->", json.dumps(p.ask(q, llm=llm)))
