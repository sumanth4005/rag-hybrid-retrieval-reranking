import json
import unittest

from rag import (BM25Retriever, Chunk, FeatureReranker, HybridRetriever, Pipeline, answer, chunk_fixed,
                 chunk_sentences)

DOCS = json.load(open("data/handbook.json"))


class TestChunking(unittest.TestCase):
    def test_fixed_chunks_overlap(self):
        cs = chunk_fixed([{"id": "d", "text": " ".join(str(i) for i in range(100))}], size=40, overlap=10)
        self.assertEqual(cs[1].text.split()[0], "30")

    def test_sentence_chunks_keep_title(self):
        cs = chunk_sentences(DOCS[:1])
        self.assertTrue(all(c.text.startswith("Paid Time Off.") for c in cs))


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = chunk_sentences(DOCS)

    def test_bm25_finds_exact_terms(self):
        top = BM25Retriever(self.chunks).search("401k match vesting", 1)[0][0]
        self.assertEqual(top.doc_id, "retirement")

    def test_hybrid_returns_k_unique(self):
        res = HybridRetriever(self.chunks).search("hotel limit", 5)
        self.assertEqual(len({c.id for c, _ in res}), 5)

    def test_reranker_orders_by_score(self):
        rr = FeatureReranker(self.chunks)
        out = rr.rerank("overtime rate", BM25Retriever(self.chunks).search("overtime rate", 10), 5)
        scores = [s for _, s in out]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestAnswer(unittest.TestCase):
    def test_invalid_citation_is_rejected(self):
        bad_llm = lambda p: '{"answer": "made up", "citations": [9], "answerable": true}'
        out = answer("q", [Chunk("a#0", "a", "text")], llm=bad_llm)
        self.assertFalse(out["answerable"])

    def test_pipeline_declines_out_of_scope(self):
        self.assertFalse(Pipeline(DOCS).ask("Who is the CEO?")["answerable"])


class TestLLMGenerator(unittest.TestCase):
    def test_real_llm_adapter_with_mock_api(self):
        from llm_generator import OpenAICompatibleLLM
        sent = []

        def transport(url, payload, headers):
            sent.append(payload)
            return {"choices": [{"message": {"content": '{"answer": "18 days", "citations": [1], "answerable": true}'}}]}

        out = answer("How much PTO?", chunk_sentences(DOCS[:1]), llm=OpenAICompatibleLLM(api_key="x", transport=transport))
        self.assertTrue(out["answerable"])
        self.assertEqual(sent[0]["response_format"], {"type": "json_object"})


if __name__ == "__main__":
    unittest.main()
