from __future__ import annotations

import unittest

from deepresearch.application.evidence_retrieval import HybridEvidenceRetriever, bm25_scores
from deepresearch.domain import EvidenceSpan


def evidence(evidence_id: str, text: str) -> EvidenceSpan:
    return EvidenceSpan(
        evidence_id=evidence_id,
        paper_id="paper-1",
        document_id="doc-1",
        text=text,
        char_start=0,
        char_end=len(text),
    )


class FixtureEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 1.0], [1.0, 0.0]]


class EvidenceRetrievalTests(unittest.TestCase):
    def test_bm25_prefers_lexically_relevant_evidence(self) -> None:
        spans = [evidence("noise", "unrelated image generation"), evidence("match", "clinical retrieval improves grounded answers")]
        scores = bm25_scores("clinical retrieval", spans)
        self.assertGreater(scores[1], scores[0])

    def test_dense_signal_participates_in_rrf(self) -> None:
        spans = [evidence("lexical", "target phrase appears here"), evidence("semantic", "different vocabulary")]
        hits = HybridEvidenceRetriever(FixtureEmbeddings()).search("target phrase", spans, limit=2)
        self.assertEqual({hit.evidence.evidence_id for hit in hits}, {"lexical", "semantic"})
        semantic = next(hit for hit in hits if hit.evidence.evidence_id == "semantic")
        self.assertEqual(semantic.dense_score, 1.0)

    def test_chinese_bigrams_support_mixed_language_retrieval(self) -> None:
        spans = [evidence("zh", "该研究提出了证据检索与引用验证方法"), evidence("other", "图像生成模型")]
        hits = HybridEvidenceRetriever().search("证据检索", spans, limit=1)
        self.assertEqual(hits[0].evidence.evidence_id, "zh")


if __name__ == "__main__":
    unittest.main()
