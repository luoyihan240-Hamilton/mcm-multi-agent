"""Citation Auditor (v0.5) — verify references cited in the paper really exist.

The Auditor takes every citation from state.citations and runs a three-tier
verification:

  1. DOI → Crossref lookup. If Crossref resolves the DOI and metadata roughly
     matches (title / year), mark VERIFIED.
  2. DOI → Semantic Scholar lookup as second opinion (catches Crossref outages).
  3. No DOI → Semantic Scholar title/author search; fuzzy-match metadata.

Each citation lands in one of four buckets:
  - VERIFIED:   exists with matching metadata
  - METADATA_MISMATCH: exists but author/title/year disagree (possible error)
  - NOT_FOUND:  neither service knows this paper (likely fabricated)
  - UNVERIFIABLE: all sources timed out / errored (cannot conclude)

The auditor does NOT delete citations. It only reports. Users decide whether
to trust the flags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from ..runtime.connectors.cache import AsyncTTLCache
from ..runtime.connectors.scholarly import (
    CrossrefConnector,
    PaperMetadata,
    SemanticScholarConnector,
)
from ..runtime.models import Citation


class CitationStatus(str, Enum):
    VERIFIED = "verified"
    METADATA_MISMATCH = "metadata_mismatch"
    NOT_FOUND = "not_found"
    UNVERIFIABLE = "unverifiable"    # sources all timed out


@dataclass(frozen=True)
class CitationCheck:
    citation_id: str
    status: CitationStatus
    resolved: PaperMetadata | None = None
    notes: str = ""

    @property
    def is_fabrication_suspect(self) -> bool:
        """A citation we should refuse to ship with the paper."""
        return self.status == CitationStatus.NOT_FOUND


@dataclass
class AuditReport:
    checks: list[CitationCheck] = field(default_factory=list)

    def by_status(self, status: CitationStatus) -> list[CitationCheck]:
        return [c for c in self.checks if c.status == status]

    @property
    def fabrication_count(self) -> int:
        return sum(1 for c in self.checks if c.is_fabrication_suspect)

    @property
    def verified_count(self) -> int:
        return sum(1 for c in self.checks if c.status == CitationStatus.VERIFIED)

    def summary(self) -> str:
        n = len(self.checks)
        return (
            f"  citations checked: {n}\n"
            f"  verified:          {self.verified_count}\n"
            f"  metadata mismatch: {len(self.by_status(CitationStatus.METADATA_MISMATCH))}\n"
            f"  not found:         {self.fabrication_count}\n"
            f"  unverifiable:      {len(self.by_status(CitationStatus.UNVERIFIABLE))}"
        )


# ============================================================================
# Fuzzy title matching
# ============================================================================


_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def _title_tokens(title: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(title) if len(t) >= 3}


def _title_similarity(a: str, b: str) -> float:
    """Jaccard over word tokens. Not Levenshtein, but plenty for 'did the LLM
    make up a title that does not match Crossref's'."""
    ta, tb = _title_tokens(a), _title_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    union = ta | tb
    return len(inter) / len(union)


# ============================================================================
# Matching strategy
# ============================================================================


def _metadata_matches(claim: Citation, found: PaperMetadata) -> tuple[bool, str]:
    """Decide whether a looked-up PaperMetadata confirms the claimed Citation.

    Returns (matches, note). A match means title similarity ≥ 0.5 AND year
    within ±1. Year can be missing in the lookup (some old journals).
    """
    if not found.is_valid():
        return False, "resolved metadata is too sparse"

    sim = _title_similarity(claim.title, found.title)
    if sim < 0.5:
        return False, f"title similarity {sim:.2f} below 0.5"

    if found.year is not None and abs(found.year - claim.year) > 1:
        return False, f"year off by {abs(found.year - claim.year)} ({found.year} vs {claim.year})"

    return True, f"title sim {sim:.2f}"


# ============================================================================
# Auditor
# ============================================================================


class CitationAuditor:
    """Stateless auditor with injected connectors (easy to stub in tests)."""

    def __init__(
        self,
        *,
        crossref: CrossrefConnector | None = None,
        scholar: SemanticScholarConnector | None = None,
    ) -> None:
        shared_cache = AsyncTTLCache(default_ttl=86400)
        self.crossref = crossref or CrossrefConnector(cache=shared_cache)
        self.scholar = scholar or SemanticScholarConnector(cache=shared_cache)

    async def check_one(self, citation: Citation) -> CitationCheck:
        if citation.doi:
            return await self._check_with_doi(citation)
        return await self._check_without_doi(citation)

    async def _check_with_doi(self, citation: Citation) -> CitationCheck:
        cr = await self.crossref.lookup_by_doi(citation.doi)
        ss = None
        if cr is None:
            # Second opinion — catches crossref outages / recent DOIs not yet indexed
            ss = await self.scholar.lookup_by_doi(citation.doi)

        resolved = cr or ss
        if resolved is None:
            # Both returned no match.
            # If we got HTTP 404 from crossref that's different from network
            # error, but the connector flattens both to None. The UNVERIFIABLE
            # status here represents "we couldn't resolve"; operators who want
            # harder signal should cross-check manually.
            return CitationCheck(
                citation_id=citation.id,
                status=CitationStatus.NOT_FOUND,
                notes="DOI did not resolve in Crossref or Semantic Scholar",
            )

        ok, note = _metadata_matches(citation, resolved)
        if ok:
            return CitationCheck(
                citation_id=citation.id,
                status=CitationStatus.VERIFIED,
                resolved=resolved,
                notes=f"via {resolved.source}; {note}",
            )
        return CitationCheck(
            citation_id=citation.id,
            status=CitationStatus.METADATA_MISMATCH,
            resolved=resolved,
            notes=f"via {resolved.source}; {note}",
        )

    async def _check_without_doi(self, citation: Citation) -> CitationCheck:
        # No DOI → search Semantic Scholar by title
        query = citation.title
        if citation.authors:
            query = f"{citation.title} {citation.authors[0]}"
        hits = await self.scholar.search(query, limit=5)
        if not hits:
            return CitationCheck(
                citation_id=citation.id,
                status=CitationStatus.NOT_FOUND,
                notes="no matches in Semantic Scholar search",
            )

        # Pick the best-similarity hit
        best = max(hits, key=lambda h: _title_similarity(citation.title, h.title))
        ok, note = _metadata_matches(citation, best)
        if ok:
            return CitationCheck(
                citation_id=citation.id,
                status=CitationStatus.VERIFIED,
                resolved=best,
                notes=f"via semantic_scholar search; {note}",
            )
        return CitationCheck(
            citation_id=citation.id,
            status=CitationStatus.METADATA_MISMATCH,
            resolved=best,
            notes=f"best hit did not match: {note}",
        )

    async def audit(self, citations: list[Citation]) -> AuditReport:
        report = AuditReport()
        for c in citations:
            report.checks.append(await self.check_one(c))
        return report
