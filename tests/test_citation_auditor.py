"""Citation Auditor (v0.5) + connector cache tests. Stubbed — no network."""

from __future__ import annotations

import asyncio

import pytest

from mcm.agents.citation_auditor import (
    AuditReport,
    CitationAuditor,
    CitationCheck,
    CitationStatus,
    _title_similarity,
)
from mcm.runtime.connectors.cache import AsyncTTLCache
from mcm.runtime.connectors.scholarly import (
    CrossrefConnector,
    PaperMetadata,
    SemanticScholarConnector,
)
from mcm.runtime.models import Citation


# ============================================================================
# Title similarity
# ============================================================================


def test_title_similarity_identical() -> None:
    s = _title_similarity(
        "A Study of Linear Programming", "A Study of Linear Programming",
    )
    assert s == 1.0


def test_title_similarity_disjoint() -> None:
    s = _title_similarity("Linear Programming Notes", "Neural Network Tutorial")
    assert s == 0.0


def test_title_similarity_partial() -> None:
    s = _title_similarity(
        "Optimal Control for Logistics Networks",
        "Optimal Control with Reinforcement Learning",
    )
    assert 0.2 <= s <= 0.6


def test_title_similarity_empty_strings() -> None:
    assert _title_similarity("", "anything") == 0.0
    assert _title_similarity("anything", "") == 0.0


# ============================================================================
# AsyncTTLCache
# ============================================================================


@pytest.mark.asyncio
async def test_cache_single_flight_dedupes_concurrent_misses() -> None:
    """Critical: N concurrent requests for the same key must call the fetcher
    exactly once. Dropping this means semantic_scholar gets N× traffic."""
    cache = AsyncTTLCache(default_ttl=60)
    call_count = {"n": 0}

    async def fetcher() -> str:
        call_count["n"] += 1
        await asyncio.sleep(0.02)     # simulate network
        return "result"

    results = await asyncio.gather(*(cache.get_or_fetch("k", fetcher) for _ in range(10)))
    assert all(r == "result" for r in results)
    assert call_count["n"] == 1
    assert cache.hits == 9
    assert cache.misses == 1


@pytest.mark.asyncio
async def test_cache_ttl_expiry() -> None:
    cache = AsyncTTLCache(default_ttl=0.05)
    n = {"n": 0}

    async def fetcher() -> int:
        n["n"] += 1
        return n["n"]

    assert await cache.get_or_fetch("k", fetcher) == 1
    await asyncio.sleep(0.1)
    assert await cache.get_or_fetch("k", fetcher) == 2
    assert cache.misses == 2


@pytest.mark.asyncio
async def test_cache_invalidate_forces_refetch() -> None:
    cache = AsyncTTLCache(default_ttl=3600)
    n = {"n": 0}

    async def fetcher() -> int:
        n["n"] += 1
        return n["n"]

    assert await cache.get_or_fetch("k", fetcher) == 1
    cache.invalidate("k")
    assert await cache.get_or_fetch("k", fetcher) == 2


# ============================================================================
# Stub connectors
# ============================================================================


class _StubCrossref(CrossrefConnector):
    def __init__(self, table: dict[str, PaperMetadata | None]) -> None:
        self.table = table
        self.calls: list[str] = []

    async def lookup_by_doi(self, doi: str) -> PaperMetadata | None:  # type: ignore[override]
        self.calls.append(doi)
        return self.table.get(doi)


class _StubScholar(SemanticScholarConnector):
    def __init__(
        self,
        *,
        by_doi: dict[str, PaperMetadata | None] | None = None,
        by_query: dict[str, list[PaperMetadata]] | None = None,
    ) -> None:
        self.by_doi = by_doi or {}
        self.by_query = by_query or {}
        self.doi_calls: list[str] = []
        self.search_calls: list[str] = []

    async def lookup_by_doi(self, doi: str) -> PaperMetadata | None:  # type: ignore[override]
        self.doi_calls.append(doi)
        return self.by_doi.get(doi)

    async def search(self, query: str, *, limit: int = 5) -> list[PaperMetadata]:  # type: ignore[override]
        self.search_calls.append(query)
        # naive: first matching substring
        for needle, hits in self.by_query.items():
            if needle.lower() in query.lower():
                return hits[:limit]
        return []


# ============================================================================
# Auditor — per-status outcomes
# ============================================================================


def _citation(**kwargs) -> Citation:
    defaults = dict(
        id="c1", type="journal", authors=["Chen, Y."],
        year=2022, title="A Study of Linear Programming",
        venue="J. Ops Research", doi="", url="", provenance_hash="",
    )
    defaults.update(kwargs)
    return Citation(**defaults)


@pytest.mark.asyncio
async def test_verified_via_crossref_match() -> None:
    crossref = _StubCrossref({
        "10.1/test": PaperMetadata(
            doi="10.1/test", title="A Study of Linear Programming",
            authors=["Chen, Y."], year=2022, venue="JOR",
            source="crossref",
        ),
    })
    scholar = _StubScholar()
    auditor = CitationAuditor(crossref=crossref, scholar=scholar)

    check = await auditor.check_one(_citation(doi="10.1/test"))
    assert check.status == CitationStatus.VERIFIED
    assert check.resolved is not None
    assert check.resolved.source == "crossref"
    # Scholar not called because Crossref answered
    assert scholar.doi_calls == []


@pytest.mark.asyncio
async def test_falls_back_to_scholar_when_crossref_misses() -> None:
    crossref = _StubCrossref({"10.2/new": None})
    scholar = _StubScholar(by_doi={
        "10.2/new": PaperMetadata(
            doi="10.2/new", title="A Study of Linear Programming",
            authors=["Chen, Y."], year=2022, venue="JOR",
            source="semantic_scholar",
        ),
    })
    auditor = CitationAuditor(crossref=crossref, scholar=scholar)

    check = await auditor.check_one(_citation(doi="10.2/new"))
    assert check.status == CitationStatus.VERIFIED
    assert check.resolved is not None
    assert check.resolved.source == "semantic_scholar"


@pytest.mark.asyncio
async def test_not_found_when_both_sources_miss() -> None:
    """Fabrication suspect: Crossref + Scholar both return None."""
    crossref = _StubCrossref({"10.999/fake": None})
    scholar = _StubScholar(by_doi={"10.999/fake": None})
    auditor = CitationAuditor(crossref=crossref, scholar=scholar)

    check = await auditor.check_one(_citation(doi="10.999/fake"))
    assert check.status == CitationStatus.NOT_FOUND
    assert check.is_fabrication_suspect is True


@pytest.mark.asyncio
async def test_metadata_mismatch_when_title_disagrees() -> None:
    """DOI resolves but the resolved paper is something completely different."""
    crossref = _StubCrossref({
        "10.3/real": PaperMetadata(
            doi="10.3/real",
            title="Neural Networks for Image Classification",   # totally unrelated
            authors=["Smith, J."], year=2022, venue="NeurIPS",
            source="crossref",
        ),
    })
    scholar = _StubScholar()
    auditor = CitationAuditor(crossref=crossref, scholar=scholar)

    check = await auditor.check_one(
        _citation(doi="10.3/real", title="A Study of Linear Programming"),
    )
    assert check.status == CitationStatus.METADATA_MISMATCH
    assert check.is_fabrication_suspect is False    # real paper, just wrong citation


@pytest.mark.asyncio
async def test_metadata_mismatch_on_year_drift() -> None:
    crossref = _StubCrossref({
        "10.4/year": PaperMetadata(
            doi="10.4/year", title="A Study of Linear Programming",
            authors=["Chen, Y."], year=2015, venue="JOR", source="crossref",
        ),
    })
    auditor = CitationAuditor(crossref=crossref, scholar=_StubScholar())

    check = await auditor.check_one(_citation(doi="10.4/year", year=2022))
    assert check.status == CitationStatus.METADATA_MISMATCH
    assert "year" in check.notes


@pytest.mark.asyncio
async def test_no_doi_uses_scholar_search() -> None:
    scholar = _StubScholar(by_query={
        "linear programming": [
            PaperMetadata(
                doi="10.5/found", title="A Study of Linear Programming",
                authors=["Chen, Y."], year=2022, venue="JOR",
                source="semantic_scholar",
            ),
        ],
    })
    auditor = CitationAuditor(
        crossref=_StubCrossref({}), scholar=scholar,
    )

    check = await auditor.check_one(_citation(doi=""))
    assert check.status == CitationStatus.VERIFIED
    assert scholar.search_calls        # was actually searched


@pytest.mark.asyncio
async def test_no_doi_no_hits_is_not_found() -> None:
    auditor = CitationAuditor(
        crossref=_StubCrossref({}), scholar=_StubScholar(by_query={}),
    )
    check = await auditor.check_one(_citation(doi=""))
    assert check.status == CitationStatus.NOT_FOUND


# ============================================================================
# Audit batch
# ============================================================================


@pytest.mark.asyncio
async def test_audit_report_aggregates_counts() -> None:
    crossref = _StubCrossref({
        "10.1/good": PaperMetadata(
            doi="10.1/good", title="A Study of Linear Programming",
            authors=["Chen, Y."], year=2022, venue="JOR", source="crossref",
        ),
        "10.2/fake": None,
    })
    scholar = _StubScholar(by_doi={"10.2/fake": None})
    auditor = CitationAuditor(crossref=crossref, scholar=scholar)

    citations = [
        _citation(id="c1", doi="10.1/good"),
        _citation(id="c2", doi="10.2/fake"),
    ]
    report = await auditor.audit(citations)
    assert len(report.checks) == 2
    assert report.verified_count == 1
    assert report.fabrication_count == 1
    summary = report.summary()
    assert "verified:" in summary
    assert "not found:" in summary


def test_report_is_fabrication_suspect_only_for_not_found() -> None:
    """Regression: METADATA_MISMATCH is a real paper citation, just wrong.
    It should NOT be flagged as fabrication (that would be too aggressive)."""
    c1 = CitationCheck(citation_id="x", status=CitationStatus.METADATA_MISMATCH)
    c2 = CitationCheck(citation_id="y", status=CitationStatus.UNVERIFIABLE)
    c3 = CitationCheck(citation_id="z", status=CitationStatus.NOT_FOUND)
    assert c1.is_fabrication_suspect is False
    assert c2.is_fabrication_suspect is False
    assert c3.is_fabrication_suspect is True
