"""Real-model generator for the RAG answer step (OpenAI-compatible chat API).

Plugs into rag.answer(..., llm=OpenAICompatibleLLM()). It asks for JSON output, and rag.answer
still validates that every citation points to a retrieved chunk, so a model that invents a
source is declined automatically.

    export LLM_API_KEY=...  LLM_MODEL=gpt-4o-mini  [LLM_BASE_URL=...]
    python evaluate_llm.py
"""
from __future__ import annotations

import json
import os
import urllib.request


class OpenAICompatibleLLM:
    def __init__(self, model=None, base_url=None, api_key=None, timeout=30.0, transport=None):
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.timeout, self.transport = timeout, transport or self._post

    def _post(self, url, payload, headers):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def __call__(self, prompt: str) -> str:
        payload = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                   "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = self.transport(f"{self.base_url}/chat/completions", payload, headers)
        return resp["choices"][0]["message"]["content"]
