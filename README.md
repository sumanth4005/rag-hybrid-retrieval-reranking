# RAG Pipeline: Chunking, Hybrid Retrieval and Reranking

A small, fully inspectable retrieval-augmented generation (RAG) pipeline over a fictional employee handbook, with an evaluation grid that measures how **chunking**, **sparse vs dense vs hybrid retrieval** and **reranking** change retrieval quality, and a grounded answer step with **structured JSON output and citation validation**.

Everything runs offline (no API key, no model download). Each stage is an interface, so a real embedding model, cross-encoder or LLM can be plugged in without changing the evaluation.

## Pipeline (`rag.py`)

```
question -> chunks (fixed / sentence-window) -> retrieve (BM25 | dense | hybrid RRF)
         -> rerank (optional) -> prompt with numbered sources -> JSON {answer, citations, answerable}
         -> citation validation (citations must point to retrieved chunks, else decline)
```

| Stage | Options |
|---|---|
| Chunking | fixed 40-word windows with 10-word overlap; 2-sentence sliding windows prefixed with the section title |
| Sparse retrieval | BM25 (`rank-bm25`) |
| Dense retrieval | `LSAEmbedder` (TF-IDF word + char n-grams → truncated SVD, 64 dims). Any `fit`/`encode` embedder fits the same slot (e.g. sentence-transformers) |
| Hybrid | Reciprocal Rank Fusion of BM25 and dense rankings (k = 60) |
| Reranking | `FeatureReranker`: IDF-weighted query coverage + query-bigram matches + dense similarity on the top 20 candidates (fixed weights, not tuned on the test questions) |
| Generation | any `prompt -> str` callable. The offline default is an extractive stand-in that quotes the best-matching source sentence |

```bash
pip install -r requirements.txt
python rag.py           # three example questions (offline)
python evaluate.py      # writes results/retrieval.md, retrieval.csv, failures.md
python -m unittest -v   # 8 tests
```

**Run the answer step with a real LLM** (any OpenAI-compatible API, including a local Ollama or vLLM server):

```bash
export LLM_API_KEY=...  LLM_MODEL=gpt-4o-mini   # or LLM_BASE_URL=http://localhost:11434/v1
python evaluate_llm.py   # grounded-citation rate and refusals with the real model
```

`llm_generator.py` requests JSON output, and `rag.answer()` still rejects any citation that doesn't point to a retrieved chunk.

### Use a real LLM for the answer step

`llm_providers.py` adds Google Gemini and any OpenAI-compatible endpoint (standard library only, with timeouts and retries on 429/5xx). Retrieval stays the same; only the generator changes, and the same citation validation applies.

```bash
export GEMINI_API_KEY=...        # or OPENAI_API_KEY (+ OPENAI_BASE_URL for Azure, vLLM, Ollama)
python rag.py --llm gemini "Can I fly business class to Europe?"
python evaluate.py --llm gemini  # re-scores grounding and refusals with the real model
```

## Results (44 questions over 18 handbook sections, `results/retrieval.md`)

| Chunking | Retrieval | Rerank | Recall@1 | Recall@3 | MRR@10 |
|---|---|---|---|---|---|
| fixed | BM25 | no | 0.795 | 0.909 | 0.852 |
| fixed | BM25 | yes | 0.818 | 0.932 | 0.885 |
| sentence | BM25 | yes | 0.841 | 0.932 | 0.895 |
| sentence | hybrid | no | 0.818 | 0.909 | 0.876 |
| sentence | hybrid | yes | 0.864 | 0.977 | 0.920 |
| **sentence** | **dense** | **no** | **0.909** | **0.977** | **0.943** |

**Findings**
- **Sentence-window chunks beat fixed windows** for every retriever: keeping the section title in each chunk gives it context.
- **Dense beat BM25** because questions use different words from the handbook ("maternity leave" vs "parental leave", "work from home" vs "remote").
- **Hybrid RRF without reranking was *worse* than dense alone here**: BM25's misses pulled good dense results down. Fusion is not automatically better.
- **The reranker helped BM25 and hybrid (+4-5 points recall@1) but slightly hurt dense**, so it's worth its ~6 ms per query only on top of a weaker first stage.
- With 44 questions, one question is 2.3 points, so small differences are not significant.

**Answer step (best retrieval configuration):**

| Generator | Answers citing the correct section | Unanswerable questions declined | Answerable questions wrongly declined |
|---|---|---|---|
| Offline extractive stand-in | 35/44 | 4/6 | 3/44 |
| **Gemini 3.5 Flash-Lite** (real model) | **42/44** | **6/6** | 3/44 |

The real model grounds far better and never invented an answer to an out-of-scope question. It is also cautious: it declined 3 answerable questions that needed a small inference (for example, the policy names economy and premium economy but never says "no business class"). Run it yourself with `python evaluate.py --llm gemini`.

**Remaining retrieval misses** (`results/failures.md`): "maternity leave" ranked sick leave first, "daily meal allowance on a trip" matched overtime meal breaks, and "paste customer data into ChatGPT" matched the security policy, which is arguably also correct.

## Next steps

- Swap in sentence-transformers embeddings and a cross-encoder reranker; compare against these baselines.
- Grade generated answers with an LLM-as-a-judge and spot-check against human labels.
- Add query rewriting for vocabulary gaps.
