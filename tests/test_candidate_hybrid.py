from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from deepresearch.application.discovery import DiscoveryService
from deepresearch.domain import DiscoveryQuery, PaperRecord
from deepresearch.infrastructure.candidate_hybrid import (
    BgeM3CandidateHybridRanker,
    CandidateHybridOutcome,
)


def _paper(identifier: str, *, title: str, abstract: str = "topic evidence") -> PaperRecord:
    return PaperRecord(
        provider="test",
        provider_id=identifier,
        paper_id=identifier,
        canonical_key=identifier,
        title=title,
        abstract=abstract,
    )


class _FakeEmbeddings:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def create(self, *, model: str, input: list[str], encoding_format: str) -> SimpleNamespace:
        assert model == "BAAI/bge-m3"
        assert encoding_format == "float"
        self.calls.append(list(input))
        vectors = []
        for value in input:
            if value.startswith("Title: First"):
                vector = [0.0, 1.0]
            elif value.startswith("Title: Second"):
                vector = [1.0, 0.0]
            elif value.startswith("Title: Third"):
                vector = [0.8, 0.0]
            else:
                vector = [1.0, 0.0]
            vectors.append(vector)
        return SimpleNamespace(
            data=[SimpleNamespace(index=index, embedding=vector) for index, vector in enumerate(vectors)],
            usage=SimpleNamespace(prompt_tokens=len(input)),
            model="BAAI/bge-m3",
        )


class _FakeClient:
    def __init__(self) -> None:
        self.embeddings = _FakeEmbeddings()


def test_bge_candidate_hybrid_fuses_existing_order_with_dense_lane() -> None:
    client = _FakeClient()
    ranker = BgeM3CandidateHybridRanker(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_candidates=3,
        batch_size=3,
        rrf_k=1,
        client=client,
    )

    outcome = ranker.rank(
        "What is the topic?",
        [
            _paper("first", title="First lexical result"),
            _paper("second", title="Second dense result"),
            _paper("third", title="Third dense result"),
        ],
    )

    assert outcome.succeeded is True
    assert outcome.error_type is None
    assert outcome.candidate_window_size == 3
    assert outcome.embedding_requests == 2
    assert outcome.input_tokens == 4
    assert [paper.paper_id for paper in outcome.papers] == ["second", "first", "third"]
    assert outcome.papers[0].raw_metadata["candidate_hybrid_dense_rank"] == 1
    assert outcome.papers[0].raw_metadata["candidate_hybrid_base_rank"] == 2
    assert len(client.embeddings.calls) == 2


def test_dense_candidate_hybrid_uses_selected_ustc_embedding_route() -> None:
    with patch.dict(
        "os.environ",
        {
            "EMBED_PROVIDER": "ustc",
            "USTC_LLM_API_KEY": "ustc-test-key",
            "USTC_LLM_API_BASE": "https://api.llm.ustc.edu.cn/v1",
            "USTC_EMBED_MODEL": "qwen3-embedding",
            "DISCOVERY_DENSE_HYBRID_ENABLED": "true",
        },
        clear=False,
    ):
        ranker = BgeM3CandidateHybridRanker.from_environment()

    assert ranker is not None
    assert ranker.model == "qwen3-embedding"
    assert ranker.base_url == "https://api.llm.ustc.edu.cn/v1"
    assert ranker.public_configuration()["algorithm"] == "existing_order_plus_dense_embedding_rrf_v1"


def test_bge_candidate_hybrid_fails_open_to_original_order() -> None:
    class BrokenEmbeddings:
        def create(self, **_: object) -> object:
            raise RuntimeError("provider unavailable")

    ranker = BgeM3CandidateHybridRanker(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        client=SimpleNamespace(embeddings=BrokenEmbeddings()),
    )
    original = [_paper("one", title="One"), _paper("two", title="Two")]

    outcome = ranker.rank("topic", original)

    assert outcome.attempted is True
    assert outcome.succeeded is False
    assert outcome.error_type == "RuntimeError"
    assert outcome.candidate_window_size == 2
    assert outcome.papers == original


def test_discovery_service_uses_successful_candidate_hybrid_window() -> None:
    class Ranker:
        def rank(self, query: str, papers: list[PaperRecord]) -> CandidateHybridOutcome:
            assert query
            return CandidateHybridOutcome(
                papers=[paper.model_copy(deep=True) for paper in reversed(papers[:2])],
                attempted=True,
                succeeded=True,
                elapsed_seconds=0.25,
                candidate_window_size=2,
                embedding_requests=2,
                input_tokens=17,
                model="test-bge",
            )

    service = DiscoveryService([], candidate_hybrid_ranker=Ranker())
    query = DiscoveryQuery(query_text="topic", topic="topic", max_results=2)
    result = service.rank_records(
        [
            _paper("one", title="topic first"),
            _paper("two", title="topic second"),
            _paper("three", title="topic third"),
        ],
        query,
    )

    assert result.candidate_hybrid_attempted is True
    assert result.candidate_hybrid_succeeded is True
    assert result.candidate_hybrid_window_size == 2
    assert result.candidate_hybrid_output_size == 2
    assert result.candidate_hybrid_embedding_requests == 2
    assert result.candidate_hybrid_input_tokens == 17
    assert result.candidate_hybrid_model == "test-bge"
    assert [paper.paper_id for paper in result.candidate_papers] == ["two", "one"]
    assert [paper.paper_id for paper in result.safe_fallback_papers] == ["two", "one"]
    assert [paper.paper_id for paper in result.papers] == ["two", "one"]
