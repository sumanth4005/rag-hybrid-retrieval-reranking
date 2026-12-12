"""Answer-level evaluation with a real LLM: grounded citations on 44 questions and refusals on
6 unanswerable ones, using the best retrieval setup (sentence chunks, dense, no rerank)."""
import json
import os
import sys

from llm_generator import OpenAICompatibleLLM
from rag import Pipeline, answer

if not (os.getenv("LLM_API_KEY") or os.getenv("LLM_BASE_URL")):
    sys.exit("Set LLM_API_KEY (or LLM_BASE_URL for a local server) to run against a real model.")

docs = json.load(open("data/handbook.json"))
qs = json.load(open("data/questions.json"))
unans = json.load(open("data/unanswerable.json"))
p, llm = Pipeline(docs), OpenAICompatibleLLM()
ask = lambda q: answer(q, [c for c, _ in p.retrieve(q, 3)], llm=llm)
grounded = sum(any(s.startswith(i["doc"] + "#") for s in ask(i["q"])["sources"]) for i in qs)
refused = sum(not ask(q)["answerable"] for q in unans)
print(f"grounded {grounded}/{len(qs)} | declined unanswerable {refused}/{len(unans)} | model {llm.model}")
