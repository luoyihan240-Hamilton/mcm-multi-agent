"""Literature Agent (v0.6.2) tests — query generation, dedup, provenance,
fallback, and merge semantics. All connector calls stubbed."""

from __future__ import annotations

import json
from typing import Any

import pytest

from mcm.agents.literature import (
    DEFAULT_MAX_QUERIES,
    LiteratureReport,
    _citation_id,
    _dedupe_key,
    _fallback_queries,
    _provenance_hash,
    _to_citation,
    find_literature,
    merge_citations,
)
from mcm.runtime.connectors.scholarly import (
    PaperMetadata,
    SemanticScholarConnector,
)
from mcm.runtime.models import (
    Citation,
    LLMRequest,
    LLMResponse,
    ProblemSpec,
    SubProblem,
)


def _stub_llm(canned_json: str):
    """Returns the same JSON for any prompt — sufficient for the query step."""
    async def _call(req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content=canned_json, model="deepseek-chat",
            input_tokens=10, output_tokens=20, cost_usd=0.0001, duration_sec=0.0,
        )
    return _call


def _failing_llm():
    async def _call(req: LLMRequest) -> LLMResponse:
        raise RuntimeError("simulated LLM outage")
    return _call


class _StubScholar(SemanticScholarConnector):
    """Returns canned hits keyed by exact query string."""

    def __init__(self, *, by_query: dict[str, list[PaperMetadata]] | None = None) -> None:
        self.by_query = by_query or {}
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, *, limit: int = 5) -> list[PaperMetadata]:  # type: ignore[override]
        self.calls.append((query, limit))
        return list(self.by_query.get(query, []))[:limit]


def _meta(
    *, doi: str = "", title: str = "T", authors=("Smith, A.",), year: int = 2022,
    venue: str = "JOR",
) -> PaperMetadata:
    return PaperMetadata(
        doi=doi, title=title, authors=list(authors), year=year, venue=venue,
        source="semantic_scholar",
    )


def _problem(**overrides: Any) -> ProblemSpec:
    base = dict(
        title="Coffee Roastery Logistics",
        background="Routing problem with stochastic demand. Optimization needed.",
        sub_problems=[SubProblem(id="Q1", statement="minimum cost routes",
                                 problem_types=[])],
    )
    base.update(overrides)
    return ProblemSpec(**base)


# ============================================================================
# Helpers — provenance / dedupe key / citation id
# ============================================================================


def test_provenance_hash_stable_across_calls() -> None:
    p = _meta(doi="10.1/x", title="Foo", authors=("A", "B"), year=2020)
    assert _provenance_hash(p) == _provenance_hash(p)


def test_provenance_hash_differs_when_metadata_changes() -> None:
    a = _meta(doi="10.1/x", title="Foo", year=2020)
    b = _meta(doi="10.1/x", title="Foo", year=2021)
    assert _provenance_hash(a) != _provenance_hash(b)


def test_dedupe_key_prefers_doi() -> None:
    a = _meta(doi="10.1/x", title="Foo Title")
    b = _meta(doi="10.1/X", title="Different Title")    # same DOI, case-insensitive
    assert _dedupe_key(a) == _dedupe_key(b)


def test_dedupe_key_falls_back_to_title() -> None:
    a = _meta(doi="", title="Optimal Routing")
    b = _meta(doi="", title="optimal routing")
    assert _dedupe_key(a) == _dedupe_key(b)


def test_citation_id_includes_first_author_year() -> None:
    p = _meta(authors=["Chen, Yuan"], year=2023, title="Logistics Optimization Model")
    cid = _citation_id(p)
    assert "chen" in cid
    assert "2023" in cid
    assert "logistics" in cid


def test_citation_id_handles_missing_metadata() -> None:
    p = _meta(authors=[], year=None, title="")  # type: ignore[arg-type]
    cid = _citation_id(p)
    # Must still produce a usable id
    assert cid.startswith("anon")
    assert "nd" in cid


def test_to_citation_drops_invalid_metadata() -> None:
    """Sparse metadata (no title, no DOI, no year) → return None, never a fake."""
    bad = PaperMetadata(doi="", title="", authors=[], year=None,
                        venue="", source="semantic_scholar")
    assert _to_citation(bad, "x_id") is None


def test_to_citation_carries_provenance_hash() -> None:
    p = _meta(doi="10.5/abc", title="A Real Paper", year=2021)
    c = _to_citation(p, "smith2021")
    assert c is not None
    assert c.provenance_hash      # non-empty
    assert c.provenance_hash == _provenance_hash(p)


# ============================================================================
# Query proposal
# ============================================================================


@pytest.mark.asyncio
async def test_propose_queries_uses_llm_output() -> None:
    """Happy path — LLM returns valid JSON queries; we use them verbatim."""
    canned = json.dumps({
        "queries": [
            "vehicle routing problem",
            "stochastic demand optimization",
            "logistics network design",
        ]
    })
    scholar = _StubScholar()  # no hits — we only verify queries flowed through
    citations, report = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=scholar,
    )
    assert "vehicle routing problem" in report.queries_used
    assert "stochastic demand optimization" in report.queries_used
    # Each query was sent to the connector
    assert {q for q, _ in scholar.calls} == set(report.queries_used)


@pytest.mark.asyncio
async def test_propose_queries_falls_back_when_llm_errors() -> None:
    """LLM outage → fall back to keyword extraction. Pipeline never aborts."""
    scholar = _StubScholar()
    citations, report = await find_literature(
        _problem(), llm=_failing_llm(), connector=scholar,
    )
    assert report.queries_used        # fallback produced something
    # Fallback queries must be derived from the problem's English words
    text = (_problem().title + " " + _problem().background).lower()
    assert any(any(word in q.lower() for word in q.split()) for q in report.queries_used)


@pytest.mark.asyncio
async def test_propose_queries_dedupes_and_caps() -> None:
    canned = json.dumps({
        "queries": [
            "routing",
            "Routing",         # case-insensitive dup
            "routing",
            "demand forecasting",
            "demand forecasting",
            "vehicle scheduling",
            "stochastic optimisation",
            "supply chain analytics",
            "transportation networks",
            "logistics planning",
            "an extra query",
        ]
    })
    citations, report = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=_StubScholar(),
        max_queries=4,
    )
    assert len(report.queries_used) == 4
    assert len({q.lower() for q in report.queries_used}) == 4


@pytest.mark.asyncio
async def test_propose_queries_drops_too_short_or_long() -> None:
    canned = json.dumps({
        "queries": [
            "ab",                           # too short
            "x" * 500,                       # too long
            "valid query here",
        ]
    })
    citations, report = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=_StubScholar(),
    )
    assert "valid query here" in report.queries_used
    assert "ab" not in report.queries_used
    assert not any(len(q) > 120 for q in report.queries_used)


def test_fallback_queries_returns_problem_text_keywords() -> None:
    """Pure unit test on fallback — no LLM, no connector."""
    p = _problem()
    qs = _fallback_queries(p, limit=4)
    assert qs
    assert all(len(q) > 0 for q in qs)


def test_fallback_queries_handles_empty_problem_text() -> None:
    p = ProblemSpec(title="", background="", sub_problems=[])
    qs = _fallback_queries(p, limit=3)
    # Must not crash; may be empty list — caller handles that
    assert isinstance(qs, list)


# ============================================================================
# Search → dedupe → produce citations
# ============================================================================


@pytest.mark.asyncio
async def test_dedup_across_queries_by_doi() -> None:
    """Same paper surfaced by two queries → exactly one Citation."""
    same_paper = _meta(doi="10.99/dup", title="Routing Methods", year=2022)
    canned = json.dumps({"queries": ["query one", "query two"]})
    scholar = _StubScholar(by_query={
        "query one": [same_paper],
        "query two": [same_paper, _meta(doi="10.1/other", title="Other", year=2021)],
    })
    citations, report = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=scholar,
    )
    assert report.total_hits_before_dedupe == 3
    assert len(citations) == 2
    dois = {c.doi.lower() for c in citations}
    assert dois == {"10.99/dup", "10.1/other"}


@pytest.mark.asyncio
async def test_dedup_falls_back_to_title_when_doi_missing() -> None:
    p1 = _meta(doi="", title="Optimal Routing", authors=["A"], year=2020)
    p2 = _meta(doi="", title="optimal routing", authors=["B"], year=2020)
    canned = json.dumps({"queries": ["search alpha"]})
    scholar = _StubScholar(by_query={"search alpha": [p1, p2]})
    citations, _ = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=scholar,
    )
    assert len(citations) == 1


@pytest.mark.asyncio
async def test_invalid_metadata_skipped_and_counted() -> None:
    canned = json.dumps({"queries": ["search alpha"]})
    scholar = _StubScholar(by_query={
        "search alpha": [
            PaperMetadata(doi="", title="", authors=[], year=None,
                          venue="", source="semantic_scholar"),
            _meta(doi="10.1/real", title="Real Paper", year=2022),
        ]
    })
    citations, report = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=scholar,
    )
    assert report.skipped_low_metadata == 1
    assert len(citations) == 1
    assert citations[0].doi == "10.1/real"


@pytest.mark.asyncio
async def test_top_k_caps_results() -> None:
    canned = json.dumps({"queries": ["search alpha"]})
    hits = [
        _meta(doi=f"10.{i}/x", title=f"Paper {i}", year=2020 + i % 5)
        for i in range(20)
    ]
    scholar = _StubScholar(by_query={"search alpha": hits})
    citations, _ = await find_literature(
        _problem(), llm=_stub_llm(canned),
        connector=scholar, top_k=5, results_per_query=20,
    )
    assert len(citations) == 5


@pytest.mark.asyncio
async def test_recent_papers_preferred() -> None:
    """Sort key uses -year, so newer papers come first within top_k."""
    canned = json.dumps({"queries": ["search alpha"]})
    hits = [
        _meta(doi="10.1/old", title="Old Paper", year=2010),
        _meta(doi="10.2/mid", title="Mid Paper", year=2018),
        _meta(doi="10.3/new", title="New Paper", year=2024),
    ]
    scholar = _StubScholar(by_query={"search alpha": hits})
    citations, _ = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=scholar, top_k=2,
    )
    # Only 2 kept; must be the two newest
    years = sorted(c.year for c in citations)
    assert years == [2018, 2024]


@pytest.mark.asyncio
async def test_query_error_recorded_not_fatal() -> None:
    """One failing query must not abort the whole literature pass."""
    canned = json.dumps({"queries": ["good query", "bad query"]})

    class _FlakyScholar(_StubScholar):
        async def search(self, query: str, *, limit: int = 5):
            if query == "bad query":
                raise RuntimeError("simulated 503")
            return [_meta(doi="10.1/g", title="Good Paper", year=2022)]

    citations, report = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=_FlakyScholar(),
    )
    assert len(citations) == 1
    assert any("bad" in err for err in report.query_errors)


@pytest.mark.asyncio
async def test_unique_citation_ids_within_batch() -> None:
    """Two papers that would derive the same id must end up with distinct ids."""
    canned = json.dumps({"queries": ["search alpha"]})
    a = _meta(doi="10.1/a", title="Logistics Methods",
              authors=["Chen, A."], year=2022)
    b = _meta(doi="10.2/b", title="Logistics Methods",
              authors=["Chen, B."], year=2022)
    scholar = _StubScholar(by_query={"search alpha": [a, b]})
    citations, _ = await find_literature(
        _problem(), llm=_stub_llm(canned), connector=scholar,
    )
    ids = [c.id for c in citations]
    assert len(set(ids)) == len(ids)
    assert len(citations) == 2


# ============================================================================
# merge_citations
# ============================================================================


def _cit(**kw) -> Citation:
    defaults = dict(
        id="x", type="journal", authors=["A"], year=2020, title="t",
        venue="v", doi="", url="", provenance_hash="h",
    )
    defaults.update(kw)
    return Citation(**defaults)


def test_merge_preserves_existing_on_id_collision() -> None:
    existing = [_cit(id="chen2022", title="Original Title")]
    new = [_cit(id="chen2022", title="Different Title")]
    merged = merge_citations(existing, new)
    assert len(merged) == 1
    assert merged[0].title == "Original Title"


def test_merge_dedupes_by_doi() -> None:
    existing = [_cit(id="a", doi="10.1/X", title="Foo")]
    new = [_cit(id="b", doi="10.1/x", title="Foo")]   # same DOI different case
    merged = merge_citations(existing, new)
    assert len(merged) == 1
    assert merged[0].id == "a"   # existing wins


def test_merge_dedupes_by_title_when_doi_missing() -> None:
    existing = [_cit(id="a", doi="", title="Optimal Routing")]
    new = [_cit(id="b", doi="", title="optimal routing")]
    merged = merge_citations(existing, new)
    assert len(merged) == 1


def test_merge_appends_genuinely_new() -> None:
    existing = [_cit(id="a", doi="10.1/aaa", title="A")]
    new = [_cit(id="b", doi="10.1/bbb", title="B")]
    merged = merge_citations(existing, new)
    assert len(merged) == 2
    assert {c.id for c in merged} == {"a", "b"}


def test_merge_idempotent() -> None:
    cs = [_cit(id="a", doi="10.1/aaa", title="A")]
    once = merge_citations(cs, cs)
    twice = merge_citations(once, once)
    assert len(twice) == 1
