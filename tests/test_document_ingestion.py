from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from deepresearch.domain import PaperRecord, SourceDocument
from deepresearch.infrastructure.documents import (
    AcquisitionPolicy,
    AcquiredDocument,
    DoHPublicDnsResolver,
    DocumentFetcher,
    EvidenceIngestionService,
    IngestionOutcome,
    MarkupEvidenceExtractor,
    PdfEvidenceExtractor,
)


def record(**overrides) -> PaperRecord:
    payload = {
        "provider": "fixture",
        "provider_id": "p1",
        "paper_id": "paper-1",
        "canonical_key": "doi:10.1/test",
        "title": "Evidence Paper",
        "merged_providers": ["fixture"],
        "pdf_url": "https://papers.example.test/paper.pdf",
        "is_open_access": True,
    }
    payload.update(overrides)
    return PaperRecord(**payload)


class StaticPublicDnsResolver:
    def __init__(self, addresses=(), *, error: Exception | None = None) -> None:
        self.addresses = tuple(addresses)
        self.error = error
        self.hostnames: list[str] = []

    def resolve(self, hostname: str):
        self.hostnames.append(hostname)
        if self.error is not None:
            raise self.error
        return self.addresses


class FakePage:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract_text(self) -> str:
        return self.text


class FakeReader:
    def __init__(self, pages: list[FakePage]) -> None:
        self.pages = pages


class DocumentSecurityTests(unittest.TestCase):
    def test_transport_timeouts_are_operator_configurable_with_safe_fallbacks(self) -> None:
        with patch.dict(
            os.environ,
            {
                "DOCUMENT_CONNECT_TIMEOUT_SECONDS": "15",
                "DOCUMENT_READ_TIMEOUT_SECONDS": "45",
                "DOCUMENT_REQUEST_ATTEMPTS": "3",
                "DOCUMENT_RETRY_BACKOFF_SECONDS": "1.25",
            },
            clear=False,
        ):
            configured = AcquisitionPolicy()
        self.assertEqual(configured.connect_timeout_seconds, 15.0)
        self.assertEqual(configured.read_timeout_seconds, 45.0)
        self.assertEqual(configured.request_attempts, 3)
        self.assertEqual(configured.retry_backoff_seconds, 1.25)

        with patch.dict(
            os.environ,
            {
                "DOCUMENT_CONNECT_TIMEOUT_SECONDS": "600",
                "DOCUMENT_READ_TIMEOUT_SECONDS": "invalid",
                "DOCUMENT_REQUEST_ATTEMPTS": "99",
                "DOCUMENT_RETRY_BACKOFF_SECONDS": "99",
            },
            clear=False,
        ):
            fallback = AcquisitionPolicy()
        self.assertEqual(fallback.connect_timeout_seconds, 5.0)
        self.assertEqual(fallback.read_timeout_seconds, 30.0)
        self.assertEqual(fallback.request_attempts, 2)
        self.assertEqual(fallback.retry_backoff_seconds, 0.5)

    def test_transient_transport_failure_retries_but_deterministic_http_error_does_not(self) -> None:
        class FakeResponse:
            headers: dict[str, str] = {}

            def __init__(self, status_code: int) -> None:
                self.status_code = status_code
                self.closed = False

            def close(self) -> None:
                self.closed = True

        class FlakySession:
            def __init__(self) -> None:
                self.calls = 0
                self.response = FakeResponse(200)

            def get(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise requests.exceptions.SSLError("fixture TLS interruption")
                return self.response

        addresses = [(2, 1, 6, "", ("8.8.8.8", 443))]
        with tempfile.TemporaryDirectory() as directory:
            flaky = FlakySession()
            fetcher = DocumentFetcher(
                directory,
                session=flaky,
                policy=AcquisitionPolicy(request_attempts=2, retry_backoff_seconds=0),
            )
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", return_value=addresses):
                response, _ = fetcher._open_validated_response("https://papers.example.test/paper.pdf")
            self.assertIs(response, flaky.response)
            self.assertEqual(flaky.calls, 2)

            forbidden = FakeResponse(403)

            class ForbiddenSession:
                def __init__(self) -> None:
                    self.calls = 0

                def get(self, *args, **kwargs):
                    self.calls += 1
                    return forbidden

            forbidden_session = ForbiddenSession()
            no_retry = DocumentFetcher(
                directory,
                session=forbidden_session,
                policy=AcquisitionPolicy(request_attempts=3, retry_backoff_seconds=0),
            )
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", return_value=addresses):
                response, _ = no_retry._open_validated_response(
                    "https://papers.example.test/forbidden.pdf"
                )
            self.assertEqual(response.status_code, 403)
            self.assertEqual(forbidden_session.calls, 1)

    def test_fetcher_rejects_private_network_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory)
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
                with self.assertRaisesRegex(ValueError, "non-public"):
                    fetcher.acquire(record(pdf_url="https://localhost/paper.pdf"))

    def test_fetcher_validates_redirect_target_before_following_it(self) -> None:
        class RedirectResponse:
            status_code = 302
            headers = {"Location": "http://127.0.0.1/internal.pdf"}

            def close(self) -> None:
                pass

        class FakeSession:
            def __init__(self) -> None:
                self.calls = 0

            def get(self, *args, **kwargs):
                self.calls += 1
                return RedirectResponse()

        session = FakeSession()
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory, session=session)

            def addresses(host, port, type):
                address = "127.0.0.1" if host == "127.0.0.1" else "8.8.8.8"
                return [(2, 1, 6, "", (address, port))]

            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", side_effect=addresses):
                with self.assertRaisesRegex(ValueError, "non-public"):
                    fetcher.acquire(record(pdf_url="https://public.example.test/redirect"))
        self.assertEqual(session.calls, 1)

    def test_each_fake_ip_redirect_host_is_independently_verified_by_doh(self) -> None:
        class FakeResponse:
            def __init__(self, status_code: int, location: str | None = None) -> None:
                self.status_code = status_code
                self.headers = {"Location": location} if location else {}

            def close(self) -> None:
                pass

        class FakeSession:
            def __init__(self) -> None:
                self.responses = [
                    FakeResponse(302, "https://cdn.example.test/paper.pdf"),
                    FakeResponse(200),
                ]

            def get(self, *args, **kwargs):
                return self.responses.pop(0)

        public_dns = StaticPublicDnsResolver(["8.8.8.8"])
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(
                directory,
                session=FakeSession(),
                policy=AcquisitionPolicy(trusted_dns_proxy_networks=("198.18.0.0/15",)),
                public_dns_resolver=public_dns,
            )
            with patch(
                "deepresearch.infrastructure.documents.socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("198.18.0.14", 443))],
            ):
                _, final_url = fetcher._open_validated_response(
                    "https://papers.example.test/redirect"
                )
        self.assertEqual(final_url, "https://cdn.example.test/paper.pdf")
        self.assertEqual(public_dns.hostnames, ["papers.example.test", "cdn.example.test"])

    def test_benchmark_dns_proxy_address_requires_explicit_trust(self) -> None:
        addresses = [(2, 1, 6, "", ("198.18.0.14", 443))]
        public_dns = StaticPublicDnsResolver(["8.8.8.8"])
        with tempfile.TemporaryDirectory() as directory:
            strict_fetcher = DocumentFetcher(
                directory,
                policy=AcquisitionPolicy(trusted_dns_proxy_networks=()),
            )
            trusted_fetcher = DocumentFetcher(
                directory,
                policy=AcquisitionPolicy(
                    trusted_dns_proxy_networks=("198.18.0.0/15",),
                ),
                public_dns_resolver=public_dns,
            )
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", return_value=addresses):
                with self.assertRaisesRegex(ValueError, "non-public"):
                    strict_fetcher._validate_remote_url("https://papers.example.test/paper.pdf")
                resolved = trusted_fetcher._validate_remote_url("https://papers.example.test/paper.pdf")
        self.assertEqual({str(address) for address in resolved}, {"198.18.0.14"})
        self.assertEqual(public_dns.hostnames, ["papers.example.test"])

    def test_trusted_dns_proxy_never_authorizes_literal_or_local_targets(self) -> None:
        policy = AcquisitionPolicy(trusted_dns_proxy_networks=("198.18.0.0/15",))
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory, policy=policy)
            for url in (
                "https://198.18.0.14/paper.pdf",
                "https://host.docker.internal/paper.pdf",
                "https://localhost/paper.pdf",
            ):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "non-public"):
                    fetcher._validate_remote_url(url)

    def test_trusted_dns_proxy_configuration_is_confined_to_benchmark_ranges(self) -> None:
        for network in ("10.0.0.0/8", "127.0.0.0/8", "0.0.0.0/0"):
            with self.subTest(network=network), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "IANA benchmarking ranges"):
                    DocumentFetcher(
                        directory,
                        policy=AcquisitionPolicy(trusted_dns_proxy_networks=(network,)),
                    )

    def test_fake_ip_dns_requires_nonempty_all_public_doh_answers(self) -> None:
        cases = [
            ("empty", StaticPublicDnsResolver([]), "no public addresses"),
            ("private", StaticPublicDnsResolver(["10.0.0.8"]), "non-public"),
            ("mixed", StaticPublicDnsResolver(["8.8.8.8", "127.0.0.1"]), "non-public"),
            ("failure", StaticPublicDnsResolver(error=TimeoutError("fixture timeout")), "unable to verify"),
        ]
        system_answers = [(2, 1, 6, "", ("198.18.0.14", 443))]
        for label, public_dns, error_pattern in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                fetcher = DocumentFetcher(
                    directory,
                    policy=AcquisitionPolicy(trusted_dns_proxy_networks=("198.18.0.0/15",)),
                    public_dns_resolver=public_dns,
                )
                with patch(
                    "deepresearch.infrastructure.documents.socket.getaddrinfo",
                    return_value=system_answers,
                ):
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        fetcher._validate_remote_url("https://papers.example.test/paper.pdf")

    def test_doh_fallback_is_not_used_for_mixed_system_dns_answers(self) -> None:
        public_dns = StaticPublicDnsResolver(["8.8.8.8"])
        addresses = [
            (2, 1, 6, "", ("8.8.8.8", 443)),
            (2, 1, 6, "", ("198.18.0.14", 443)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(
                directory,
                policy=AcquisitionPolicy(trusted_dns_proxy_networks=("198.18.0.0/15",)),
                public_dns_resolver=public_dns,
            )
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", return_value=addresses):
                with self.assertRaisesRegex(ValueError, "non-public"):
                    fetcher._validate_remote_url("https://papers.example.test/paper.pdf")
        self.assertEqual(public_dns.hostnames, [])

    def test_doh_resolver_queries_both_a_and_aaaa_and_rejects_nxdomain(self) -> None:
        class FakeDohResponse:
            status_code = 200

            def __init__(self, payload) -> None:
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def json(self):
                return self.payload

        class FakeDohSession:
            def __init__(self, payloads) -> None:
                self.payloads = payloads
                self.record_types: list[str] = []

            def get(self, url, **kwargs):
                record_type = kwargs["params"]["type"]
                self.record_types.append(record_type)
                return FakeDohResponse(self.payloads[record_type])

        session = FakeDohSession(
            {
                "A": {"Status": 0, "Answer": [{"type": 1, "data": "8.8.8.8"}]},
                "AAAA": {"Status": 0, "Answer": [{"type": 28, "data": "2001:4860:4860::8888"}]},
            }
        )
        resolver = DoHPublicDnsResolver(session=session)
        self.assertEqual(
            set(resolver.resolve("papers.example.test")),
            {"8.8.8.8", "2001:4860:4860::8888"},
        )
        self.assertEqual(session.record_types, ["A", "AAAA"])

        nxdomain = DoHPublicDnsResolver(
            session=FakeDohSession(
                {
                    "A": {"Status": 3},
                    "AAAA": {"Status": 3},
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "successful DNS response"):
            nxdomain.resolve("missing.example.test")

    def test_doh_resolver_retries_transient_transport_failure(self) -> None:
        class FakeDohResponse:
            status_code = 200

            def __init__(self, payload) -> None:
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def json(self):
                return self.payload

        class FlakyDohSession:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def get(self, url, **kwargs):
                record_type = kwargs["params"]["type"]
                self.calls.append(record_type)
                if self.calls == ["A"]:
                    raise requests.exceptions.Timeout("fixture timeout")
                address = "8.8.8.8" if record_type == "A" else "2001:4860:4860::8888"
                answer_type = 1 if record_type == "A" else 28
                return FakeDohResponse(
                    {"Status": 0, "Answer": [{"type": answer_type, "data": address}]}
                )

        session = FlakyDohSession()
        resolver = DoHPublicDnsResolver(session=session, attempts=2, sleeper=lambda _: None)
        self.assertEqual(len(resolver.resolve("papers.example.test")), 2)
        self.assertEqual(session.calls, ["A", "A", "AAAA"])

    def test_all_non_global_dns_answers_are_rejected_including_shared_space(self) -> None:
        cases = ("10.0.0.8", "100.64.0.8", "192.0.2.8", "224.0.0.8")
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory)
            for address in cases:
                with self.subTest(address=address), patch(
                    "deepresearch.infrastructure.documents.socket.getaddrinfo",
                    return_value=[(2, 1, 6, "", (address, 443))],
                ):
                    with self.assertRaisesRegex(ValueError, "non-public"):
                        fetcher._validate_remote_url("https://papers.example.test/paper.pdf")

    def test_mixed_public_and_private_dns_answers_fail_closed(self) -> None:
        addresses = [
            (2, 1, 6, "", ("8.8.8.8", 443)),
            (2, 1, 6, "", ("10.0.0.8", 443)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory)
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo", return_value=addresses):
                with self.assertRaisesRegex(ValueError, "non-public"):
                    fetcher._validate_remote_url("https://papers.example.test/paper.pdf")

    def test_embedded_credentials_are_rejected_before_dns_or_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory)
            with patch("deepresearch.infrastructure.documents.socket.getaddrinfo") as resolver:
                with self.assertRaisesRegex(ValueError, "embedded credentials"):
                    fetcher._validate_remote_url("https://127.0.0.1@papers.example.test/paper.pdf")
        resolver.assert_not_called()

    def test_connected_peer_must_match_the_preflight_dns_answer(self) -> None:
        class FakeSocket:
            def getpeername(self):
                return "10.0.0.9", 443

        class FakeResponse:
            status_code = 200
            headers: dict[str, str] = {}
            raw = SimpleNamespace(_connection=SimpleNamespace(sock=FakeSocket()))

            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True

        class FakeSession:
            def __init__(self) -> None:
                self.response = FakeResponse()

            def get(self, *args, **kwargs):
                return self.response

        session = FakeSession()
        with tempfile.TemporaryDirectory() as directory:
            fetcher = DocumentFetcher(directory, session=session)
            with patch(
                "deepresearch.infrastructure.documents.socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("8.8.8.8", 443))],
            ):
                with self.assertRaisesRegex(ValueError, "peer did not match"):
                    fetcher._open_validated_response("https://papers.example.test/paper.pdf")
        self.assertTrue(session.response.closed)

    def test_ingestion_skips_unverified_access_before_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            service = EvidenceIngestionService(fetcher=DocumentFetcher(directory))
            outcome = service.ingest([record(is_open_access=None)])
            self.assertEqual(outcome.skipped, {"paper-1": "open_access_not_verified"})
            self.assertEqual(outcome.documents, [])


class BoundedIngestionTests(unittest.TestCase):
    def test_concurrent_waves_backfill_failures_without_exceeding_success_budget(self) -> None:
        class ConcurrentFixture(EvidenceIngestionService):
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.first_wave = threading.Barrier(2)
                self.active = 0
                self.max_active = 0

            def _ingest_independently(self, paper: PaperRecord) -> IngestionOutcome:
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    if paper.paper_id in {"first-fails", "first-succeeds"}:
                        self.first_wave.wait(timeout=2)
                    if paper.paper_id == "first-fails":
                        return IngestionOutcome(
                            documents=[],
                            evidence=[],
                            skipped={},
                            errors={paper.paper_id: "fixture_failure"},
                        )
                    return IngestionOutcome(
                        documents=[
                            SourceDocument(
                                document_id=f"doc-{paper.paper_id}",
                                paper_id=paper.paper_id,
                                kind="pdf",
                                access_status="open_access",
                            )
                        ],
                        evidence=[],
                        skipped={},
                        errors={},
                    )
                finally:
                    with self.lock:
                        self.active -= 1

        papers = [
            record(paper_id="first-fails", provider_id="first-fails"),
            record(paper_id="first-succeeds", provider_id="first-succeeds"),
            record(paper_id="backfill-succeeds", provider_id="backfill-succeeds"),
            record(paper_id="budgeted", provider_id="budgeted"),
        ]
        service = ConcurrentFixture()
        batch = service.ingest_bounded(papers, max_documents=2, max_workers=2)

        self.assertEqual(service.max_active, 2)
        self.assertEqual(batch.attempted_paper_ids, ["first-fails", "first-succeeds", "backfill-succeeds"])
        self.assertEqual(batch.unattempted_paper_ids, ["budgeted"])
        self.assertEqual(len(batch.outcome.documents), 2)
        self.assertIn("first-fails", batch.outcome.errors)


class PdfEvidenceTests(unittest.TestCase):
    def test_extractor_preserves_page_and_character_location(self) -> None:
        text = "Evidence grounded retrieval improves factual precision. " * 25
        document = SourceDocument(
            document_id="doc-1",
            paper_id="paper-1",
            kind="pdf",
            content_sha256="a" * 64,
            access_status="open_access",
        )
        acquired = AcquiredDocument(document=document, path=Path("fixture.pdf"))
        extractor = PdfEvidenceExtractor(chunk_chars=500, overlap_chars=50)
        with patch("deepresearch.infrastructure.documents.PdfReader", return_value=FakeReader([FakePage(text), FakePage("Second page evidence.")])):
            parsed_document, spans = extractor.extract(acquired)
        self.assertEqual(parsed_document.page_count, 2)
        self.assertGreaterEqual(len(spans), 3)
        self.assertEqual({span.page_number for span in spans}, {1, 2})
        self.assertTrue(all(span.char_start is not None and span.char_end > span.char_start for span in spans))
        self.assertTrue(all(span.is_full_text for span in spans))

    def test_html_extractor_ignores_scripts_and_preserves_character_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.html"
            path.write_text(
                "<html><body><h1>Results</h1><p>Grounded retrieval improved factual precision in the evaluation.</p>"
                "<script>ignore secret runtime text</script><p>Latency remained stable.</p></body></html>",
                encoding="utf-8",
            )
            document = SourceDocument(
                document_id="doc-html",
                paper_id="paper-1",
                kind="html",
                content_sha256="c" * 64,
                access_status="open_access",
            )
            _, spans = MarkupEvidenceExtractor(chunk_chars=400).extract(AcquiredDocument(document=document, path=path))
        self.assertEqual(len(spans), 1)
        self.assertNotIn("secret runtime", spans[0].text)
        self.assertIsNone(spans[0].page_number)
        self.assertEqual(spans[0].char_start, 0)
        self.assertGreater(spans[0].char_end, spans[0].char_start)

    def test_markup_extractor_rejects_access_challenge_pages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenge.html"
            path.write_text(
                "<html><body><h1>Radware Bot Manager Captcha</h1>"
                "<p>We apologize for the inconvenience. Please verify you are human.</p></body></html>",
                encoding="utf-8",
            )
            document = SourceDocument(
                document_id="doc-challenge",
                paper_id="paper-1",
                kind="html",
                content_sha256="e" * 64,
                access_status="open_access",
            )
            with self.assertRaisesRegex(ValueError, "access challenge"):
                MarkupEvidenceExtractor().extract(AcquiredDocument(document=document, path=path))

    def test_xml_full_text_uses_the_same_safe_visible_text_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.xml"
            path.write_text("<article><title>Method</title><p>XML evidence preserves source-level offsets.</p></article>", encoding="utf-8")
            document = SourceDocument(
                document_id="doc-xml",
                paper_id="paper-1",
                kind="xml",
                content_sha256="d" * 64,
                access_status="open_access",
            )
            _, spans = MarkupEvidenceExtractor(chunk_chars=400).extract(AcquiredDocument(document=document, path=path))
        self.assertIn("XML evidence", spans[0].text)
        self.assertEqual(spans[0].provenance["document_kind"], "xml")


if __name__ == "__main__":
    unittest.main()
