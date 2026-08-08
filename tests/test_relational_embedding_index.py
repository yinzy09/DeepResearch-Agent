from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from deepresearch.rag_pipeline import _dense_retrieve, append_sparse_records, load_sparse_records
from deepresearch.storage import reset_storage_runtime


class FixtureEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if "cat" in text.casefold() else [0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def _record(chunk_id: str, text: str) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "arxiv_id": "fixture-paper",
        "record_type": "fulltext_chunk",
        "page_content": text,
        "metadata": {"chunk_id": chunk_id, "record_type": "fulltext_chunk"},
    }


class RelationalEmbeddingIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_backend = os.environ.get("STORAGE_BACKEND")
        self.previous_path = os.environ.get("SQLITE_STORAGE_DB_PATH")
        self.previous_legacy_index = os.environ.get("LEGACY_HYBRID_INDEX_PATH")
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "embedding-index.db")
        os.environ["LEGACY_HYBRID_INDEX_PATH"] = os.path.join(self.temp_dir.name, "missing-legacy.jsonl")
        reset_storage_runtime()
        self.embeddings = FixtureEmbeddings()

    def tearDown(self) -> None:
        reset_storage_runtime()
        if self.previous_backend is None:
            os.environ.pop("STORAGE_BACKEND", None)
        else:
            os.environ["STORAGE_BACKEND"] = self.previous_backend
        if self.previous_path is None:
            os.environ.pop("SQLITE_STORAGE_DB_PATH", None)
        else:
            os.environ["SQLITE_STORAGE_DB_PATH"] = self.previous_path
        if self.previous_legacy_index is None:
            os.environ.pop("LEGACY_HYBRID_INDEX_PATH", None)
        else:
            os.environ["LEGACY_HYBRID_INDEX_PATH"] = self.previous_legacy_index
        self.temp_dir.cleanup()

    def test_embeddings_are_persisted_with_chunks_and_ranked_by_cosine(self) -> None:
        count = append_sparse_records(
            [_record("cats", "cat retrieval evidence"), _record("dogs", "dog retrieval evidence")],
            embedding_provider=self.embeddings,
        )
        self.assertEqual(count, 2)
        self.assertTrue(all(record["embedding"] for record in load_sparse_records()))

        with patch("deepresearch.rag_pipeline.get_embedding_provider", return_value=self.embeddings):
            results = _dense_retrieve("cat benchmark")

        self.assertEqual(results[0]["chunk_id"], "cats")
        self.assertGreater(results[0]["dense_score"], results[1]["dense_score"])

    def test_legacy_chunks_without_vectors_are_backfilled_in_a_bounded_batch(self) -> None:
        append_sparse_records([_record("legacy", "cat legacy evidence")])
        self.assertEqual(load_sparse_records()[0]["embedding"], [])

        with patch("deepresearch.rag_pipeline.get_embedding_provider", return_value=self.embeddings):
            results = _dense_retrieve("cat evidence")

        self.assertEqual(results[0]["chunk_id"], "legacy")
        self.assertEqual(load_sparse_records()[0]["embedding"], [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
