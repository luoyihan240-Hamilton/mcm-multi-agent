"""Literature Agent (v0.6.2) — extract keywords from the ProblemSpec and pull
real, verifiable references from Semantic Scholar.

Feeds `state.citations` so `mcm audit-citations` finally has real data, and
Writer can weave actual literature into the problem analysis + methodology
sections instead of inventing names.

Two-step pipeline:
  1. Ask the LLM for 5-8 search queries derived from the problem title,
     background and sub-problems. (Cheap: one 'chat' tier call.)
  2. Run each query through SemanticScholarConnector, dedupe by DOI/title,
     keep top-K by citation count.

Anti-fabrication discipline:
  - Citations only come from connector responses — LLM never invents metadata
  - Each Citation carries provenance_hash = sha256 of the raw PaperMetadata
    dict it was derived from, so the auditor can verify "this came from a
    real search result, not an LLM hallucination"
  - Dedupe by DOI first (canonical), then lowercased title as fallback
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field

from ..runtime.connectors.scholarly import (
    PaperMetadata,
    SemanticScholarConnector,
)
from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import Citation, LLMRequest, ProblemSpec

log = logging.getLogger("mcm.literature")


DEFAULT_MAX_QUERIES = 6
DEFAULT_RESULTS_PER_QUERY = 5
DEFAULT_TOP_K = 15


QUERY_SYSTEM_PROMPT = """You design scholarly search queries for a modelling-
competition paper. Given the problem's title, background and sub-problems,
propose 5-8 short English search queries (3-8 words each) that will find
relevant methodology and application papers.

Output JSON only:
{
  "queries": ["...", "..."]
}

Rules:
- Keep queries in English even when the paper is Chinese (Semantic Scholar
  indexes English much better).
- Favour method+domain pairs ("traveling salesman reinforcement learning"),
  avoid generic single words.
- Do not invent paper titles — only search terms.
"""


@dataclass
class LiteratureReport:
    queries_used: list[str] = field(default_factory=list)
    total_hits_before_dedupe: int = 0
    citations_added: list[Citation] = field(default_factory=list)
    skipped_low_metadata: int = 0
    # Failures do not raise — we degrade gracefully. Recorded for observability.
    query_errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"  queries run:     {len(self.queries_used)}\n"
            f"  raw hits:        {self.total_hits_before_dedupe}\n"
            f"  skipped (metadata too sparse): {self.skipped_low_metadata}\n"
            f"  citations added: {len(self.citations_added)}\n"
            f"  query errors:    {len(self.query_errors)}"
        )


# ============================================================================
# Query generation
# ============================================================================


async def _propose_queries(
    problem: ProblemSpec, *, llm: LLMCaller, max_queries: int = DEFAULT_MAX_QUERIES,
) -> list[str]:
    """Ask LLM for search queries. Defensive parsing — on any malformed output
    fall back to keyword extraction from the problem text."""
    sub_bits = "\n".join(
        f"- {sp.id}: {sp.statement[:200]}" for sp in problem.sub_problems[:6]
    )
    user_prompt = (
        f"# Problem title\n{problem.title}\n\n"
        f"# Background\n{problem.background[:1500]}\n\n"
        f"# Sub-problems\n{sub_bits}\n\n"
        f"Propose up to {max_queries} search queries."
    )
    req = LLMRequest(
        messages=[
            {"role": "system", "content": QUERY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        model="chat",
        temperature=0.3,
        max_tokens=600,
        response_format="json_object",
    )
    try:
        resp = await llm(req)
        parsed = extract_json(resp.content)
    except Exception as e:  # noqa: BLE001
        log.warning("literature: query generation failed (%s); falling back", e)
        return _fallback_queries(problem, max_queries)

    raw = parsed.get("queries") or []
    queries = [
        q.strip() for q in raw
        if isinstance(q, str) and 3 <= len(q.strip()) <= 120
    ]
    # Trim + dedupe while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= max_queries:
            break
    return out or _fallback_queries(problem, max_queries)


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z-]{2,}")


def _fallback_queries(problem: ProblemSpec, limit: int) -> list[str]:
    """Last-resort keyword extraction if the LLM fails."""
    text = " ".join([problem.title, problem.background])
    # Extract English word tokens length >=4, take top frequent
    words = [w.lower() for w in _WORD_RE.findall(text) if len(w) >= 4]
    if not words:
        return [problem.title[:80]] if problem.title else []
    # Frequency pass
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    top = sorted(counts.items(), key=lambda x: -x[1])[:limit * 2]
    # Pair consecutive tops as 2-word queries
    picks = [w for w, _ in top]
    queries = [f"{picks[i]} {picks[i + 1]}" for i in range(0, len(picks) - 1, 2)]
    return queries[:limit]


# ============================================================================
# Dedup + provenance
# ============================================================================


def _provenance_hash(p: PaperMetadata) -> str:
    """Stable hash over the authoritative fields. Same paper → same hash
    regardless of the search query that surfaced it."""
    canon = (
        f"{p.source}|{p.doi.lower()}|{p.title.strip().lower()}|"
        f"{p.year or 0}|{';'.join(sorted(p.authors))}"
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _dedupe_key(p: PaperMetadata) -> str:
    if p.doi:
        return f"doi:{p.doi.lower()}"
    return f"title:{p.title.strip().lower()}"


def _citation_id(p: PaperMetadata) -> str:
    """Produce a stable-ish citation id users can type: family_year_word.

    Author-name parsing: BibTeX-style "Lastname, Firstname" → take the part
    before the comma. Plain "Firstname Lastname" → take the last token.
    """
    first_author_last = ""
    if p.authors:
        raw = p.authors[0].strip()
        if "," in raw:
            family = raw.split(",", 1)[0].strip()
            first_author_last = family.split()[-1].lower() if family else ""
        else:
            parts = raw.split()
            if parts:
                first_author_last = parts[-1].lower()
    if not first_author_last:
        first_author_last = "anon"
    year = str(p.year) if p.year else "nd"
    title_token = ""
    if p.title:
        words = _WORD_RE.findall(p.title)
        if words:
            title_token = words[0].lower()
    if not title_token:
        title_token = uuid.uuid4().hex[:6]
    return f"{first_author_last}{year}{title_token}"


# Type mapping from semantic scholar venue hints to our Citation.type Literal.
# We keep conservative defaults — unrecognised venues become "journal".
_VENUE_TYPE_HINTS: dict[str, str] = {}


def _pick_citation_type(p: PaperMetadata) -> str:
    venue = (p.venue or "").lower()
    if "conference" in venue or "workshop" in venue or "proceedings" in venue:
        return "conference"
    if "thesis" in venue or "dissertation" in venue:
        return "thesis"
    if "book" in venue:
        return "book"
    return "journal"


def _to_citation(p: PaperMetadata, cid: str) -> Citation | None:
    if not p.is_valid():
        return None
    return Citation(
        id=cid,
        type=_pick_citation_type(p),  # type: ignore[arg-type]
        authors=list(p.authors),
        year=p.year or 0,
        title=p.title,
        venue=p.venue,
        doi=p.doi,
        url=f"https://doi.org/{p.doi}" if p.doi else "",
        provenance_hash=_provenance_hash(p),
    )


# ============================================================================
# Public entrypoint
# ============================================================================


async def find_literature(
    problem: ProblemSpec,
    *,
    llm: LLMCaller,
    connector: SemanticScholarConnector | None = None,
    max_queries: int = DEFAULT_MAX_QUERIES,
    results_per_query: int = DEFAULT_RESULTS_PER_QUERY,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[list[Citation], LiteratureReport]:
    """Generate queries, search, dedupe, produce a sorted list of Citations.

    Returns (citations, report). Caller is responsible for merging the
    citations into state.citations (typically via an orchestrator stage).
    """
    scholar = connector or SemanticScholarConnector()
    report = LiteratureReport()

    queries = await _propose_queries(problem, llm=llm, max_queries=max_queries)
    report.queries_used = list(queries)

    # Collect hits across queries, dedup as we go.
    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    # Track (metadata, -citation_count) so we can sort at the end.
    candidates: list[tuple[PaperMetadata, int]] = []

    for q in queries:
        try:
            hits = await scholar.search(q, limit=results_per_query)
        except Exception as e:  # noqa: BLE001
            report.query_errors.append(f"{q}: {e}")
            continue
        report.total_hits_before_dedupe += len(hits)
        for h in hits:
            if not h.is_valid():
                report.skipped_low_metadata += 1
                continue
            key = _dedupe_key(h)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            # Semantic Scholar doesn't expose a citation count on the dataclass;
            # use recency as a proxy (newer first, then alphabetic tiebreak).
            candidates.append((h, -(h.year or 0)))

    # Sort: recent papers first (newer often = more relevant for methodology).
    candidates.sort(key=lambda x: x[1])
    candidates = candidates[:top_k]

    citations: list[Citation] = []
    for meta, _ in candidates:
        cid_base = _citation_id(meta)
        cid = cid_base
        # Ensure uniqueness within this batch (rare but possible for same
        # author/year/first-title-word).
        suffix = 1
        while cid in seen_ids:
            suffix += 1
            cid = f"{cid_base}{suffix}"
        seen_ids.add(cid)
        c = _to_citation(meta, cid)
        if c is not None:
            citations.append(c)

    report.citations_added = list(citations)
    return citations, report


def merge_citations(existing: list[Citation], new: list[Citation]) -> list[Citation]:
    """Merge two citation lists, preferring existing on id collision.

    Dedupes across both DOI and id so running find-references twice doesn't
    create duplicates of the same paper with different ids."""
    out: list[Citation] = list(existing)
    seen_ids = {c.id for c in existing}
    seen_dois = {c.doi.lower() for c in existing if c.doi}
    seen_titles = {c.title.strip().lower() for c in existing if c.title}

    for c in new:
        if c.id in seen_ids:
            continue
        if c.doi and c.doi.lower() in seen_dois:
            continue
        if c.title.strip().lower() in seen_titles:
            continue
        out.append(c)
        seen_ids.add(c.id)
        if c.doi:
            seen_dois.add(c.doi.lower())
        seen_titles.add(c.title.strip().lower())
    return out
