"""Authorized document acquisition and location-preserving evidence extraction."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence
from urllib.parse import urljoin, urlparse
from uuid import uuid4

import requests
from pypdf import PdfReader
from requests.utils import select_proxy

from deepresearch.domain import DocumentKind, EvidenceSpan, PaperRecord, SourceDocument


_DNS_PROXY_ENV = "DOCUMENT_TRUSTED_DNS_PROXY_NETWORKS"
_DNS_PROXY_ALLOWED_SUPERNETS = (
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("2001:2::/48"),
)
_LOCAL_HOSTNAME_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
)
# A literal, globally routed endpoint avoids recursively depending on the
# system fake-IP DNS mapping that this resolver is verifying. Cloudflare's
# certificate covers 1.1.1.1 and the endpoint serves the documented JSON API.
_DOH_ENDPOINT = "https://1.1.1.1/dns-query"
_TRANSIENT_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


def _configured_dns_proxy_networks() -> tuple[str, ...]:
    raw = str(os.getenv(_DNS_PROXY_ENV, "") or "").strip()
    if not raw:
        return ()
    return tuple(item for item in re.split(r"[,;\s]+", raw) if item)


def _bounded_timeout_from_env(
    name: str,
    *,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if minimum <= value <= maximum else default


def _configured_connect_timeout() -> float:
    return _bounded_timeout_from_env(
        "DOCUMENT_CONNECT_TIMEOUT_SECONDS",
        default=5.0,
        minimum=1.0,
        maximum=60.0,
    )


def _configured_read_timeout() -> float:
    return _bounded_timeout_from_env(
        "DOCUMENT_READ_TIMEOUT_SECONDS",
        default=30.0,
        minimum=5.0,
        maximum=300.0,
    )


def _bounded_int_from_env(name: str, *, default: int, minimum: int, maximum: int) -> int:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if minimum <= value <= maximum else default


def _configured_request_attempts() -> int:
    return _bounded_int_from_env(
        "DOCUMENT_REQUEST_ATTEMPTS",
        default=2,
        minimum=1,
        maximum=4,
    )


def _configured_retry_backoff() -> float:
    return _bounded_timeout_from_env(
        "DOCUMENT_RETRY_BACKOFF_SECONDS",
        default=0.5,
        minimum=0.0,
        maximum=5.0,
    )


class PublicDnsResolver(Protocol):
    def resolve(self, hostname: str) -> Sequence[str]: ...


class DoHPublicDnsResolver:
    """Resolve origin A and AAAA records through a fixed, independent DoH service."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        timeout: tuple[float, float] = (5.0, 10.0),
        attempts: int = 2,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.session = session or requests.Session()
        self.timeout = timeout
        self.attempts = max(1, min(int(attempts), 3))
        self.sleeper = sleeper

    def resolve(self, hostname: str) -> Sequence[str]:
        addresses: set[str] = set()
        for record_type, expected_type in (("A", 1), ("AAAA", 28)):
            response = self._query(hostname, record_type)
            with response:
                if response.status_code != 200:
                    raise ValueError("trusted DNS-over-HTTPS resolver returned a non-success status")
                try:
                    payload = response.json()
                except Exception as exc:
                    raise ValueError("trusted DNS-over-HTTPS resolver returned invalid JSON") from exc
            if not isinstance(payload, dict) or payload.get("Status") != 0:
                raise ValueError("trusted DNS-over-HTTPS resolver did not return a successful DNS response")
            answers = payload.get("Answer") or []
            if not isinstance(answers, list):
                raise ValueError("trusted DNS-over-HTTPS resolver returned malformed DNS answers")
            for answer in answers:
                if not isinstance(answer, dict) or answer.get("type") != expected_type:
                    continue
                candidate = str(answer.get("data") or "").strip()
                if candidate:
                    addresses.add(candidate)
        if not addresses:
            raise ValueError("trusted DNS-over-HTTPS resolver returned no A or AAAA addresses")
        return tuple(sorted(addresses))

    def _query(self, hostname: str, record_type: str) -> requests.Response:
        for attempt in range(self.attempts):
            try:
                response = self.session.get(
                    _DOH_ENDPOINT,
                    params={"name": hostname, "type": record_type},
                    headers={"Accept": "application/dns-json", "User-Agent": "DeepResearch/2.0 DNS-verification"},
                    allow_redirects=False,
                    timeout=self.timeout,
                )
            except requests.RequestException:
                if attempt + 1 >= self.attempts:
                    raise
                self.sleeper(0.25 * (2**attempt))
                continue
            if response.status_code not in _TRANSIENT_HTTP_STATUSES or attempt + 1 >= self.attempts:
                return response
            response.close()
            self.sleeper(0.25 * (2**attempt))
        raise RuntimeError("unreachable DNS-over-HTTPS retry state")


@dataclass(frozen=True)
class AcquisitionPolicy:
    require_open_access: bool = True
    max_bytes: int = 50 * 1024 * 1024
    connect_timeout_seconds: float = field(default_factory=_configured_connect_timeout)
    read_timeout_seconds: float = field(default_factory=_configured_read_timeout)
    request_attempts: int = field(default_factory=_configured_request_attempts)
    retry_backoff_seconds: float = field(default_factory=_configured_retry_backoff)
    allowed_schemes: tuple[str, ...] = ("https", "http")
    max_redirects: int = 5
    trusted_dns_proxy_networks: tuple[str, ...] = field(default_factory=_configured_dns_proxy_networks)


@dataclass
class AcquiredDocument:
    document: SourceDocument
    path: Path


@dataclass
class IngestionOutcome:
    documents: list[SourceDocument]
    evidence: list[EvidenceSpan]
    skipped: dict[str, str]
    errors: dict[str, str]


@dataclass
class BoundedIngestionOutcome:
    outcome: IngestionOutcome
    attempted_paper_ids: list[str]
    unattempted_paper_ids: list[str]


class DocumentFetcher:
    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        session: requests.Session | None = None,
        policy: AcquisitionPolicy | None = None,
        public_dns_resolver: PublicDnsResolver | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.storage_dir = Path(storage_dir or os.getenv("RESEARCH_DOCUMENT_DIR", "research_papers/v2")).resolve()
        self.session = session or requests.Session()
        self.policy = policy or AcquisitionPolicy()
        self._trusted_dns_proxy_networks = _parse_trusted_dns_proxy_networks(
            self.policy.trusted_dns_proxy_networks
        )
        self.public_dns_resolver = public_dns_resolver or DoHPublicDnsResolver()
        self.sleeper = sleeper

    def acquire(self, paper: PaperRecord) -> AcquiredDocument | None:
        if not paper.pdf_url:
            return None
        if self.policy.require_open_access and paper.is_open_access is not True:
            return None
        temporary_dir = self.storage_dir / ".tmp"
        temporary_dir.mkdir(parents=True, exist_ok=True)
        temporary = temporary_dir / f"{uuid4().hex}.part"
        final_url = paper.pdf_url
        content_type = ""
        total = 0
        digest = hashlib.sha256()
        try:
            response, final_url = self._open_validated_response(paper.pdf_url)
            with response:
                response.raise_for_status()
                content_length = _safe_int(response.headers.get("Content-Length"))
                if content_length and content_length > self.policy.max_bytes:
                    raise ValueError(f"document exceeds maximum size of {self.policy.max_bytes} bytes")
                content_type = str(response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                kind = _document_kind(content_type, final_url)
                if kind is None:
                    raise ValueError(f"unsupported document content type: {content_type}")
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > self.policy.max_bytes:
                            raise ValueError(f"document exceeds maximum size of {self.policy.max_bytes} bytes")
                        digest.update(chunk)
                        handle.write(chunk)
            content_hash = digest.hexdigest()
            if not content_hash or total == 0:
                raise ValueError("downloaded document is empty")
            target_dir = self.storage_dir / paper.paper_id[:2]
            target_dir.mkdir(parents=True, exist_ok=True)
            suffix = {DocumentKind.PDF: ".pdf", DocumentKind.HTML: ".html", DocumentKind.XML: ".xml"}[kind]
            target = target_dir / f"{paper.paper_id}-{content_hash[:16]}{suffix}"
            if target.exists():
                temporary.unlink(missing_ok=True)
            else:
                temporary.replace(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        document_id = "doc_" + hashlib.sha256(f"{paper.paper_id}|{content_hash}".encode("utf-8")).hexdigest()[:32]
        document = SourceDocument(
            document_id=document_id,
            paper_id=paper.paper_id,
            kind=kind,
            source_url=final_url,
            local_uri=target.as_posix(),
            content_sha256=content_hash,
            access_status="open_access",
            parser_name="pypdf" if kind == DocumentKind.PDF else "stdlib_html_parser",
            parser_version=_pypdf_version() if kind == DocumentKind.PDF else sys.version.split()[0],
            metadata={"content_type": content_type, "bytes": total},
        )
        return AcquiredDocument(document=document, path=target)

    def _open_validated_response(self, value: str):
        current_url = value
        for redirect_count in range(self.policy.max_redirects + 1):
            response = self._request_validated(current_url)
            if response.status_code not in {301, 302, 303, 307, 308}:
                return response, current_url
            location = str(response.headers.get("Location") or "").strip()
            response.close()
            if not location:
                raise ValueError("document redirect is missing a Location header")
            if redirect_count >= self.policy.max_redirects:
                raise ValueError("document exceeds the maximum redirect count")
            current_url = urljoin(current_url, location)
        raise ValueError("document exceeds the maximum redirect count")

    def _request_validated(self, url: str) -> requests.Response:
        attempts = max(1, min(int(self.policy.request_attempts), 4))
        for attempt in range(attempts):
            resolved_addresses = self._validate_remote_url(url)
            try:
                response = self.session.get(
                    url,
                    stream=True,
                    allow_redirects=False,
                    timeout=(self.policy.connect_timeout_seconds, self.policy.read_timeout_seconds),
                    headers={"User-Agent": "DeepResearch/2.0 document-acquisition"},
                )
            except requests.RequestException:
                if attempt + 1 >= attempts:
                    raise
                self._retry_pause(attempt)
                continue
            try:
                self._validate_response_peer(url, response, resolved_addresses)
            except Exception:
                response.close()
                raise
            if response.status_code not in _TRANSIENT_HTTP_STATUSES or attempt + 1 >= attempts:
                return response
            response.close()
            self._retry_pause(attempt)
        raise RuntimeError("unreachable document retry state")

    def _retry_pause(self, attempt: int) -> None:
        delay = min(self.policy.retry_backoff_seconds * (2**attempt), 5.0)
        if delay > 0:
            self.sleeper(delay)

    def _validate_remote_url(self, value: str) -> frozenset[ipaddress.IPv4Address | ipaddress.IPv6Address]:
        parsed = urlparse(str(value or ""))
        if parsed.scheme.lower() not in self.policy.allowed_schemes or not parsed.hostname:
            raise ValueError("document URL must use an allowed HTTP scheme and hostname")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("document URL must not contain embedded credentials")
        hostname = parsed.hostname.rstrip(".").casefold()
        literal_address = _ip_address_or_none(hostname)
        if literal_address is not None:
            if not _is_public_address(literal_address):
                raise ValueError("document URL resolves to a non-public network address")
            return frozenset({literal_address})
        if _is_local_hostname(hostname):
            raise ValueError("document URL resolves to a non-public network address")
        try:
            default_port = 443 if parsed.scheme.lower() == "https" else 80
            raw_addresses = {
                entry[4][0]
                for entry in socket.getaddrinfo(
                    hostname,
                    parsed.port or default_port,
                    type=socket.SOCK_STREAM,
                )
            }
        except socket.gaierror as exc:
            raise ValueError(f"unable to resolve document host: {hostname}") from exc
        if not raw_addresses:
            raise ValueError(f"unable to resolve document host: {hostname}")
        addresses: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
        for raw_address in raw_addresses:
            try:
                address = ipaddress.ip_address(raw_address)
            except ValueError as exc:
                raise ValueError("document host resolved to an invalid network address") from exc
            addresses.add(address)
        if all(self._is_trusted_dns_proxy_address(address) for address in addresses):
            self._verify_public_origin_with_doh(hostname)
        elif any(not _is_public_address(address) for address in addresses):
            # Mixed public/fake-IP answers are also rejected. DoH fallback is
            # intentionally limited to an all-fake-IP system answer so a real
            # private address can never be hidden in a mixed response.
            raise ValueError("document URL resolves to a non-public network address")
        return frozenset(addresses)

    def _is_trusted_dns_proxy_address(
        self,
        address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    ) -> bool:
        return any(address in network for network in self._trusted_dns_proxy_networks)

    def _verify_public_origin_with_doh(self, hostname: str) -> None:
        try:
            raw_addresses = self.public_dns_resolver.resolve(hostname)
        except Exception as exc:
            raise ValueError("unable to verify document host through trusted DNS-over-HTTPS") from exc
        if not raw_addresses:
            raise ValueError("trusted DNS-over-HTTPS verification returned no public addresses")
        verified: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
        for raw_address in raw_addresses:
            try:
                address = ipaddress.ip_address(str(raw_address).split("%", 1)[0])
            except ValueError as exc:
                raise ValueError("trusted DNS-over-HTTPS verification returned an invalid address") from exc
            if not _is_public_address(address):
                raise ValueError("trusted DNS-over-HTTPS verification returned a non-public address")
            verified.add(address)
        if not verified:
            raise ValueError("trusted DNS-over-HTTPS verification returned no public addresses")

    def _validate_response_peer(
        self,
        url: str,
        response: requests.Response,
        resolved_addresses: frozenset[ipaddress.IPv4Address | ipaddress.IPv6Address],
    ) -> None:
        """Close the validation/request DNS-rebinding gap when urllib3 exposes its peer."""

        if self._selected_proxy(url):
            # The connected peer is the explicitly configured proxy, not the
            # document origin. The origin hostname and every redirect are still
            # validated independently above.
            return
        peer = _response_peer_address(response)
        if peer is None:
            return
        if peer not in resolved_addresses:
            raise ValueError("document connection peer did not match the validated DNS addresses")
        if not _is_public_address(peer) and not self._is_trusted_dns_proxy_address(peer):
            raise ValueError("document connection peer is a non-public network address")

    def _selected_proxy(self, url: str) -> str | None:
        try:
            settings = self.session.merge_environment_settings(url, {}, False, None, None)
            return select_proxy(url, settings.get("proxies") or {})
        except Exception:
            # Proxy discovery must never turn a rejected URL into an accepted
            # one. Falling back to direct-peer validation is fail-closed.
            return None


class PdfEvidenceExtractor:
    def __init__(self, *, chunk_chars: int = 1800, overlap_chars: int = 180) -> None:
        self.chunk_chars = max(400, chunk_chars)
        self.overlap_chars = max(0, min(overlap_chars, self.chunk_chars // 3))

    def extract(self, acquired: AcquiredDocument) -> tuple[SourceDocument, list[EvidenceSpan]]:
        reader = PdfReader(str(acquired.path))
        spans: list[EvidenceSpan] = []
        for page_index, page in enumerate(reader.pages, start=1):
            text = _normalize_page_text(page.extract_text() or "")
            if not text:
                continue
            for start, end, chunk in _chunk_text(text, self.chunk_chars, self.overlap_chars):
                evidence_id = _evidence_id(acquired.document.document_id, page_index, start, chunk)
                spans.append(
                    EvidenceSpan(
                        evidence_id=evidence_id,
                        paper_id=acquired.document.paper_id,
                        document_id=acquired.document.document_id,
                        text=chunk,
                        page_number=page_index,
                        char_start=start,
                        char_end=end,
                        source_url=acquired.document.source_url,
                        extraction_method="pypdf_text",
                        confidence=0.85,
                        is_full_text=True,
                        provenance={"content_sha256": acquired.document.content_sha256, "parser": "pypdf"},
                    )
                )
        document = acquired.document.model_copy(update={"page_count": len(reader.pages)})
        return document, spans


class MarkupEvidenceExtractor:
    """Extract visible HTML/XML text while preserving stable document offsets."""

    def __init__(self, *, chunk_chars: int = 1800, overlap_chars: int = 180) -> None:
        self.chunk_chars = max(400, chunk_chars)
        self.overlap_chars = max(0, min(overlap_chars, self.chunk_chars // 3))

    def extract(self, acquired: AcquiredDocument) -> tuple[SourceDocument, list[EvidenceSpan]]:
        parser = _VisibleMarkupParser()
        parser.feed(acquired.path.read_text(encoding="utf-8", errors="replace"))
        text = _normalize_page_text("\n".join(parser.blocks))
        if not text:
            raise ValueError("markup document yielded no visible text")
        if _looks_like_access_challenge(text):
            raise ValueError("markup document is an access challenge, not scholarly full text")
        spans: list[EvidenceSpan] = []
        for start, end, chunk in _chunk_text(text, self.chunk_chars, self.overlap_chars):
            evidence_id = _evidence_id(acquired.document.document_id, 0, start, chunk)
            spans.append(
                EvidenceSpan(
                    evidence_id=evidence_id,
                    paper_id=acquired.document.paper_id,
                    document_id=acquired.document.document_id,
                    text=chunk,
                    char_start=start,
                    char_end=end,
                    source_url=acquired.document.source_url,
                    extraction_method="visible_markup_text",
                    confidence=0.80,
                    is_full_text=True,
                    provenance={
                        "content_sha256": acquired.document.content_sha256,
                        "parser": "stdlib_html_parser",
                        "document_kind": acquired.document.kind.value,
                    },
                )
            )
        return acquired.document, spans


class EvidenceIngestionService:
    def __init__(
        self,
        fetcher: DocumentFetcher | None = None,
        extractor: PdfEvidenceExtractor | None = None,
        markup_extractor: MarkupEvidenceExtractor | None = None,
    ) -> None:
        self.fetcher = fetcher or DocumentFetcher()
        self.extractor = extractor or PdfEvidenceExtractor()
        self.markup_extractor = markup_extractor or MarkupEvidenceExtractor()

    def ingest(self, papers: Iterable[PaperRecord]) -> IngestionOutcome:
        documents: list[SourceDocument] = []
        evidence: list[EvidenceSpan] = []
        skipped: dict[str, str] = {}
        errors: dict[str, str] = {}
        for paper in papers:
            if not paper.pdf_url:
                skipped[paper.paper_id] = "no_pdf_url"
                continue
            if self.fetcher.policy.require_open_access and paper.is_open_access is not True:
                skipped[paper.paper_id] = "open_access_not_verified"
                continue
            try:
                acquired = self.fetcher.acquire(paper)
                if acquired is None:
                    skipped[paper.paper_id] = "not_acquired"
                    continue
                selected_extractor = self.extractor if acquired.document.kind == DocumentKind.PDF else self.markup_extractor
                document, spans = selected_extractor.extract(acquired)
                if not spans:
                    raise ValueError("document yielded no usable extractable evidence")
                documents.append(document)
                evidence.extend(spans)
            except Exception as exc:
                errors[paper.paper_id] = f"{type(exc).__name__}: {str(exc)[:500]}"
        return IngestionOutcome(documents=documents, evidence=evidence, skipped=skipped, errors=errors)

    def ingest_bounded(
        self,
        papers: Sequence[PaperRecord],
        *,
        max_documents: int,
        max_workers: int = 3,
        budget_check: Callable[[], None] | None = None,
    ) -> BoundedIngestionOutcome:
        """Acquire in bounded waves and backfill failures without exceeding the success cap."""

        candidates = list(papers)
        document_limit = max(int(max_documents), 0)
        worker_limit = max(1, min(int(max_workers), 8))
        documents: list[SourceDocument] = []
        evidence: list[EvidenceSpan] = []
        skipped: dict[str, str] = {}
        errors: dict[str, str] = {}
        attempted: list[str] = []
        cursor = 0

        while cursor < len(candidates) and len(documents) < document_limit:
            remaining = document_limit - len(documents)
            wave_size = min(worker_limit, remaining, len(candidates) - cursor)
            wave = candidates[cursor : cursor + wave_size]
            cursor += wave_size
            if budget_check is not None:
                budget_check()

            if len(wave) == 1:
                outcomes = [self._ingest_independently(wave[0])]
            else:
                with ThreadPoolExecutor(max_workers=len(wave), thread_name_prefix="document-ingest") as executor:
                    futures = [executor.submit(self._ingest_independently, paper) for paper in wave]
                    outcomes = [future.result() for future in futures]

            for paper, single in zip(wave, outcomes):
                attempted.append(paper.paper_id)
                skipped.update(single.skipped)
                errors.update(single.errors)
                accepted_documents = list(single.documents[: max(document_limit - len(documents), 0)])
                accepted_ids = {document.document_id for document in accepted_documents}
                documents.extend(accepted_documents)
                evidence.extend(span for span in single.evidence if span.document_id in accepted_ids)
            if budget_check is not None:
                budget_check()

        return BoundedIngestionOutcome(
            outcome=IngestionOutcome(
                documents=documents,
                evidence=evidence,
                skipped=skipped,
                errors=errors,
            ),
            attempted_paper_ids=attempted,
            unattempted_paper_ids=[paper.paper_id for paper in candidates[cursor:]],
        )

    def _ingest_independently(self, paper: PaperRecord) -> IngestionOutcome:
        """Use an isolated HTTP session per concurrent acquisition."""

        resolver = self.fetcher.public_dns_resolver
        if isinstance(resolver, DoHPublicDnsResolver):
            resolver = DoHPublicDnsResolver(
                timeout=resolver.timeout,
                attempts=resolver.attempts,
            )
        worker = EvidenceIngestionService(
            fetcher=DocumentFetcher(
                self.fetcher.storage_dir,
                policy=self.fetcher.policy,
                public_dns_resolver=resolver,
            ),
            extractor=self.extractor,
            markup_extractor=self.markup_extractor,
        )
        return worker.ingest([paper])


def _parse_trusted_dns_proxy_networks(
    values: Sequence[str],
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw_value in values:
        try:
            network = ipaddress.ip_network(str(raw_value or "").strip(), strict=False)
        except ValueError as exc:
            raise ValueError(f"invalid trusted DNS proxy network in {_DNS_PROXY_ENV}") from exc
        if not any(
            network.version == allowed.version and network.subnet_of(allowed)
            for allowed in _DNS_PROXY_ALLOWED_SUPERNETS
        ):
            raise ValueError(
                f"trusted DNS proxy networks in {_DNS_PROXY_ENV} must stay within IANA benchmarking ranges"
            )
        if network not in networks:
            networks.append(network)
    return tuple(networks)


def _is_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        address.is_global
        and not address.is_multicast
        and not address.is_unspecified
        and not address.is_loopback
        and not address.is_link_local
    )


def _ip_address_or_none(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _is_local_hostname(value: str) -> bool:
    normalized = str(value or "").strip().rstrip(".").casefold()
    if not normalized or "." not in normalized:
        return True
    return normalized == "localhost" or normalized.endswith(_LOCAL_HOSTNAME_SUFFIXES)


def _response_peer_address(
    response: requests.Response,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    raw = getattr(response, "raw", None)
    socket_candidates: list[object] = []
    for root_path in (
        ("_connection", "sock"),
        ("connection", "sock"),
        ("_fp", "fp", "raw", "_sock"),
    ):
        current = raw
        try:
            for attribute in root_path:
                current = getattr(current, attribute)
        except (AttributeError, TypeError):
            continue
        if current is not None:
            socket_candidates.append(current)
    for candidate in socket_candidates:
        try:
            peer_value = candidate.getpeername()[0]
            return ipaddress.ip_address(str(peer_value).split("%", 1)[0])
        except (AttributeError, IndexError, OSError, TypeError, ValueError):
            continue
    return None


def _chunk_text(text: str, chunk_chars: int, overlap_chars: int) -> Iterable[tuple[int, int, str]]:
    start = 0
    text_length = len(text)
    while start < text_length:
        target_end = min(start + chunk_chars, text_length)
        end = target_end
        if target_end < text_length:
            boundary = max(text.rfind(". ", start, target_end), text.rfind("。", start, target_end), text.rfind("\n", start, target_end))
            if boundary > start + chunk_chars // 2:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            trailing = len(text[start:end].rstrip())
            actual_start = start + leading
            actual_end = start + trailing
            yield actual_start, actual_end, chunk
        if end >= text_length:
            break
        start = max(end - overlap_chars, start + 1)


def _normalize_page_text(value: str) -> str:
    text = value.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _looks_like_access_challenge(text: str) -> bool:
    """Reject short interstitial pages that masquerade as open full text.

    Publishers commonly return HTTP 200 HTML for bot/CAPTCHA challenges.  Those
    pages are not evidence, even though their content type is technically
    supported HTML.  Require a challenge-specific phrase plus a short visible
    body so an actual scholarly article that merely discusses CAPTCHA is not
    discarded.
    """

    normalized = " ".join(str(text or "").casefold().split())
    if not normalized:
        return False
    strong_markers = (
        "radware bot manager",
        "verify you are human",
        "verify that you are human",
        "enable javascript and cookies",
        "checking your browser",
        "please wait while we verify",
        "attention required! | cloudflare",
    )
    if any(marker in normalized for marker in strong_markers):
        return len(normalized) < 8_000
    weak_markers = (
        "captcha",
        "access denied",
        "security challenge",
        "bot detection",
        "unusual traffic",
    )
    apology_markers = (
        "we apologize for the inconvenience",
        "please try again later",
        "your request has been blocked",
    )
    return (
        len(normalized) < 2_500
        and any(marker in normalized for marker in weak_markers)
        and any(marker in normalized for marker in apology_markers)
    )


def _evidence_id(document_id: str, page: int, start: int, text: str) -> str:
    digest = hashlib.sha256(f"{document_id}|{page}|{start}|{text}".encode("utf-8")).hexdigest()
    return "ev_" + digest[:32]


def _safe_int(value: str | None) -> int | None:
    try:
        return int(value) if value else None
    except ValueError:
        return None


def _pypdf_version() -> str:
    try:
        import pypdf

        return str(pypdf.__version__)
    except Exception:
        return "unknown"


def _document_kind(content_type: str, url: str) -> DocumentKind | None:
    lowered_type = str(content_type or "").casefold()
    lowered_url = str(url or "").casefold().split("?", 1)[0]
    if lowered_type == "application/pdf" or lowered_url.endswith(".pdf"):
        return DocumentKind.PDF
    if lowered_type in {"text/html", "application/xhtml+xml"} or lowered_url.endswith(('.html', '.htm')):
        return DocumentKind.HTML
    if lowered_type in {"application/xml", "text/xml"} or lowered_url.endswith(".xml"):
        return DocumentKind.XML
    if lowered_type == "application/octet-stream" and lowered_url.endswith(".pdf"):
        return DocumentKind.PDF
    return None


class _VisibleMarkupParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "noscript", "svg"}:
            self._ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript", "svg"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        cleaned = " ".join(str(data or "").split())
        if cleaned:
            self.blocks.append(cleaned)
