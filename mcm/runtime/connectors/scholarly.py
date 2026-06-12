"""Semantic Scholar + Crossref connectors — authoritative metadata for
Citation Auditor's anti-fabrication checks.

No API keys needed for either service at low volume. Both return rich
metadata (DOI, authors, year, venue) that lets us verify a citation
actually exists before we let it into the paper.

Design:
  - Thin async HTTP (httpx) — no SDK
  - Every response goes through AsyncTTLCache (24h default, metadata doesn't
    change meaningfully)
  - Graceful degradation: a service outage returns None, not a crash. The
    auditor treats None as "cannot verify" (separate status from "known bogus").
  - Polite User-Agent so Crossref doesn't throttle us harder than necessary
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from .cache import AsyncTTLCache


USER_AGENT = "mcm-multi-agent/0.5 (https://example.invalid; mailto:nobody@example.invalid)"


@dataclass(frozen=True)
class PaperMetadata:
    """What we pull back from a scholarly lookup. All fields may be empty
    strings when the source didn't provide them."""

    doi: str
    title: str
    authors: list[str]
    year: int | None
    venue: str
    source: str      # "semantic_scholar" | "crossref" | ...

    def is_valid(self) -> bool:
        """Has enough metadata to call a 'real' reference."""
        return bool(self.title) and (bool(self.year) or bool(self.doi))


# ============================================================================
# Semantic Scholar
# ============================================================================


class SemanticScholarConnector:
    """https://api.semanticscholar.org — free, no key needed at low volume."""

    BASE = "https://api.semanticscholar.org/graph/v1"

    def __init__(
        self,
        *,
        cache: AsyncTTLCache | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.cache = cache or AsyncTTLCache(default_ttl=86400)   # 24h
        self.timeout = timeout_sec

    async def search(self, query: str, *, limit: int = 5) -> list[PaperMetadata]:
        key = f"ss:search:{limit}:{query}"

        async def _fetch() -> list[PaperMetadata]:
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                try:
                    resp = await http.get(
                        f"{self.BASE}/paper/search",
                        params={
                            "query": query,
                            "limit": limit,
                            "fields": "title,authors,year,venue,externalIds",
                        },
                        headers={"User-Agent": USER_AGENT},
                    )
                except (httpx.HTTPError, httpx.NetworkError):
                    return []
            if resp.status_code != 200:
                return []
            try:
                data = resp.json()
            except json.JSONDecodeError:
                return []
            out: list[PaperMetadata] = []
            for p in data.get("data", []):
                if not isinstance(p, dict):
                    continue
                out.append(_parse_ss_item(p))
            return out

        return await self.cache.get_or_fetch(key, _fetch, ttl=86400)

    async def lookup_by_doi(self, doi: str) -> PaperMetadata | None:
        """Fetch metadata for a specific DOI. Returns None if not found."""
        if not doi:
            return None
        key = f"ss:doi:{doi.lower()}"

        async def _fetch() -> PaperMetadata | None:
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                try:
                    resp = await http.get(
                        f"{self.BASE}/paper/DOI:{doi}",
                        params={"fields": "title,authors,year,venue,externalIds"},
                        headers={"User-Agent": USER_AGENT},
                    )
                except (httpx.HTTPError, httpx.NetworkError):
                    return None
            if resp.status_code == 404:
                return None
            if resp.status_code != 200:
                return None
            try:
                return _parse_ss_item(resp.json())
            except (json.JSONDecodeError, ValueError):
                return None

        return await self.cache.get_or_fetch(key, _fetch, ttl=86400)


def _parse_ss_item(item: dict[str, Any]) -> PaperMetadata:
    external_ids = item.get("externalIds") or {}
    doi = str(external_ids.get("DOI") or "").strip()
    authors = []
    for a in (item.get("authors") or []):
        if isinstance(a, dict):
            name = str(a.get("name") or "").strip()
            if name:
                authors.append(name)
    return PaperMetadata(
        doi=doi,
        title=str(item.get("title") or "").strip(),
        authors=authors,
        year=item.get("year") if isinstance(item.get("year"), int) else None,
        venue=str(item.get("venue") or "").strip(),
        source="semantic_scholar",
    )


# ============================================================================
# Crossref
# ============================================================================


class CrossrefConnector:
    """https://api.crossref.org — DOI registry; great for verifying a DOI is real."""

    BASE = "https://api.crossref.org"

    def __init__(
        self,
        *,
        cache: AsyncTTLCache | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.cache = cache or AsyncTTLCache(default_ttl=86400)
        self.timeout = timeout_sec

    async def lookup_by_doi(self, doi: str) -> PaperMetadata | None:
        if not doi:
            return None
        key = f"cr:doi:{doi.lower()}"

        async def _fetch() -> PaperMetadata | None:
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                try:
                    resp = await http.get(
                        f"{self.BASE}/works/{doi}",
                        headers={"User-Agent": USER_AGENT},
                    )
                except (httpx.HTTPError, httpx.NetworkError):
                    return None
            if resp.status_code == 404:
                return None
            if resp.status_code != 200:
                return None
            try:
                payload = resp.json()
            except json.JSONDecodeError:
                return None
            msg = payload.get("message")
            if not isinstance(msg, dict):
                return None
            return _parse_cr_item(msg)

        return await self.cache.get_or_fetch(key, _fetch, ttl=86400)


def _parse_cr_item(msg: dict[str, Any]) -> PaperMetadata:
    # Crossref stores arrays in most fields
    titles = msg.get("title") or []
    title = str(titles[0]).strip() if titles else ""
    authors: list[str] = []
    for a in (msg.get("author") or []):
        if not isinstance(a, dict):
            continue
        given = str(a.get("given", "")).strip()
        family = str(a.get("family", "")).strip()
        full = (f"{given} {family}".strip()) or str(a.get("name", "")).strip()
        if full:
            authors.append(full)
    year: int | None = None
    date_parts = (msg.get("issued") or {}).get("date-parts") or []
    if date_parts and isinstance(date_parts[0], list) and date_parts[0]:
        try:
            year = int(date_parts[0][0])
        except (TypeError, ValueError):
            year = None
    container = msg.get("container-title") or []
    venue = str(container[0]).strip() if container else ""
    doi = str(msg.get("DOI") or "").strip()
    return PaperMetadata(
        doi=doi, title=title, authors=authors, year=year, venue=venue,
        source="crossref",
    )
