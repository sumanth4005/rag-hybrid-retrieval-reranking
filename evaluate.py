"""Grid evaluation of chunking x retrieval x reranking on 44 handbook questions.

Metrics (a hit = a retrieved chunk from the gold handbook section):
recall@1, recall@3, recall@5, MRR@10 and mean query latency.
Writes results/retrieval.md, results/retrieval.csv and results/failures.md.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from rag import Pipeline


def evaluate(p: Pipeline, qs: list[dict], k: int = 10) -> tuple[dict, list]:
    hits = {1: 0, 3: 0, 5: 0}
    rr, lat, misses = 0.0, [], []
    for item in qs:
        t0 = time.perf_counter()
        res = p.retrieve(item["q"], k)
        lat.append((time.perf_counter() - t0) * 1000)
        docs = [c.doc_id for c, _ in res]
        for n in hits:
            hits[n] += item["doc"] in docs[:n]
        rank = docs.index(item["doc"]) + 1 if item["doc"] in docs else None
        rr += 1 / rank if rank else 0
        if rank != 1:
            misses.append((item["q"], item["doc"], docs[0], rank))
    n = len(qs)
    return ({**{f"recall@{k}": round(v / n, 3) for k, v in hits.items()},
             "mrr@10": round(rr / n, 3), "ms/query": round(sum(lat) / n, 2)}, misses)


def main(llm_name: str = "extractive"):
    from rag import extractive_llm
    llm = extractive_llm
    if llm_name != "extractive":
        from llm_providers import from_env
        llm = from_env(llm_name)
    docs = json.load(open("data/handbook.json"))
    qs = json.load(open("data/questions.json"))
    os.makedirs("results", exist_ok=True)
    rows, fails = [], {}
    for chunker in ["fixed", "sentence"]:
        for retriever in ["bm25", "dense", "hybrid"]:
            for rerank in [False, True]:
                p = Pipeline(docs, chunker, retriever, rerank)
                m, misses = evaluate(p, qs)
                cfg = f"{chunker} / {retriever} / {'rerank' if rerank else 'no rerank'}"
                rows.append({"chunking": chunker, "retrieval": retriever, "rerank": rerank,
                             "chunks": len(p.chunks), **m})
                fails[cfg] = misses
    df = pd.DataFrame(rows)
    df.to_csv("results/retrieval.csv", index=False)
    best = df.sort_values(["recall@1", "mrr@10"], ascending=False).iloc[0]
    with open("results/retrieval.md", "w") as f:
        f.write(f"# Retrieval results ({len(qs)} questions, {len(docs)} handbook sections)\n\n")
        f.write(df.to_markdown(index=False) + "\n\n")
        f.write(f"Best: {best.chunking} chunks / {best.retrieval} / rerank={best.rerank} "
                f"(recall@1 {best['recall@1']}, MRR {best['mrr@10']})\n")
    key = f"{best.chunking} / {best.retrieval} / {'rerank' if best.rerank else 'no rerank'}"
    with open("results/failures.md", "w") as f:
        f.write(f"# Questions not ranked first by the best configuration ({key})\n\n")
        f.write("| Question | Gold section | Top result | Gold rank |\n|---|---|---|---|\n")
        for q, g, top, r in fails[key]:
            f.write(f"| {q} | {g} | {top} | {r or '>10'} |\n")
    # Answer-level check with the best configuration and the offline extractive generator
    p = Pipeline(docs, best.chunking, best.retrieval, bool(best.rerank))
    unans = json.load(open("data/unanswerable.json"))
    answers = []
    for i, item in enumerate(qs, 1):  # one model call per question
        answers.append(p.ask(item["q"], llm=llm))
        if llm_name != "extractive":
            print(f"  answered {i}/{len(qs)}")
    grounded = sum(any(s.startswith(item["doc"] + "#") for s in a["sources"]) for item, a in zip(qs, answers))
    false_refusals = sum(not a["answerable"] for a in answers)
    refused = sum(not p.ask(q, llm=llm)["answerable"] for q in unans)
    with open("results/retrieval.md", "a") as f:
        f.write(f"\n## Answer step (best configuration, generator: {llm_name})\n\n"
                f"- Answers citing the gold section: {grounded}/{len(qs)}\n"
                f"- Unanswerable questions correctly declined: {refused}/{len(unans)}\n"
                f"- Answerable questions wrongly declined: {false_refusals}/{len(qs)}\n")
    print(df.to_string(index=False))
    print(f"grounded {grounded}/{len(qs)}, refused {refused}/{len(unans)}, false refusals {false_refusals}")
    print("best:", key)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["extractive", "gemini", "openai"], default="extractive")
    main(ap.parse_args().llm)
