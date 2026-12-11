"""Semantic Scholar MCP Server — FastMCP entry point.

Architecture (see ``README.md`` ▸ Architecture):
    ┌────────────┐   stdio   ┌──────────┐   models    ┌──────────┐
    │ MCP client │ ────────▶│ FastMCP  │ ──────────▶│  client  │
    │ (Claude…)  │           │ (server) │  (Pydantic) │  (httpx) │
    └────────────┘           └──────────┘             └──────────┘
                                  │                        │
                                  │ TTL cache              │ rate-limit + retry
                                  │ formatters             │ Semantic Scholar
                                  ▼                        ▼  Graph / Recs API

Concerns live in focused modules; this file is the public surface — the 14
``@mcp.tool`` registrations, the FastMCP lifespan, and the ``main()`` entry —
plus back-compat re-exports so ``from semantic_scholar_mcp.server import X``
keeps working for downstream callers and the existing test suite.

Author: Santiago Maniches (ORCID: 0009-0005-6480-1987)
Organization: TOPOLOGICA LLC — https://topologica.ai
License: MIT
Repository: https://github.com/smaniches/semantic-scholar-mcp
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Awaitable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, cast, get_type_hints
from urllib.parse import urlsplit

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ContentBlock, ToolAnnotations
from pydantic import ValidationError as PydanticValidationError

from . import __version__

# Re-exports for back-compat: tests and downstream callers import these names
# from ``semantic_scholar_mcp.server``. The leading-underscore aliases preserve
# the old "private" surface while the implementations live in focused modules.
from .cache import _MAX_SIZE as _CACHE_MAX_SIZE  # noqa: F401
from .cache import _TTL as _CACHE_TTL  # noqa: F401
from .cache import _cache, cache_clear, cache_get, cache_set  # noqa: F401
from .client import (
    MAX_RETRIES,
    RECOMMENDATIONS_BASE,
    RETRY_BACKOFF_BASE,
    SEMANTIC_SCHOLAR_API_BASE,
    SEMANTIC_SCHOLAR_API_KEY,
    _execute_request_with_retry,  # noqa: F401
    close_client,
    get_client,
    get_headers,
    get_min_request_interval,
    get_request_api_key,
    handle_error,
    make_request,
)
from .errors import (
    AuthenticationError,
    NotFoundError,
    RateLimitError,
    SemanticScholarError,
    ServerError,
    ValidationError,
)
from .formatters import format_author_markdown, format_paper_markdown
from .logging_config import get_logger
from .models import (
    AUTHOR_FIELDS,
    PAPER_BULK_SEARCH_FIELDS,
    PAPER_DETAIL_FIELDS,
    PAPER_SEARCH_FIELDS,
    PAPER_SEARCH_FIELDS_LITE,
    AuthorBatchInput,
    AuthorDetailsInput,
    AuthorSearchInput,
    BulkPaperInput,
    BulkSearchInput,
    CitationExportInput,
    MultiRecommendInput,
    PaperAuthorsInput,
    PaperDetailsInput,
    PaperMatchInput,
    PaperRecommendationsInput,
    PaperSearchInput,
    ResponseFormat,
    SnippetSearchInput,
)
from .transport import parse_transport_config, run_http
from .validators import is_valid_paper_id, validate_author_id, validate_paper_id

# Back-compat aliases so legacy imports
# (``from semantic_scholar_mcp.server import _make_request``) keep resolving.
_make_request = make_request
_get_headers = get_headers
_get_client = get_client
_handle_error = handle_error
_validate_paper_id = validate_paper_id
_validate_author_id = validate_author_id
_is_valid_paper_id = is_valid_paper_id
_format_paper_markdown = format_paper_markdown
_format_author_markdown = format_author_markdown
_cache_get = cache_get
_cache_set = cache_set
_cache_clear = cache_clear

logger = get_logger()


# Reference count for _lifespan. Under stdio the lifespan is entered exactly
# once; under Streamable HTTP the MCP SDK enters it once per session (and, in
# stateless mode, once per request) while run_http() holds an outer reference
# for the whole process. Teardown must only run when the last holder exits,
# otherwise a finishing request would close the shared httpx client out from
# under concurrent in-flight requests.
_lifespan_depth = 0


@asynccontextmanager
async def _lifespan(app: FastMCP) -> AsyncIterator[None]:
    """Manage the shared HTTP client and cache across the server lifetime."""
    global _lifespan_depth
    _lifespan_depth += 1
    if _lifespan_depth == 1:
        logger.info("Starting semantic-scholar-mcp v%s", __version__)
    try:
        yield
    finally:
        _lifespan_depth -= 1
        if _lifespan_depth == 0:
            cache_clear()
            await close_client()
            logger.info("Server shutdown complete")


def _get_accepted_params(tool_name: str, tool_manager: Any) -> list[str]:
    """Extract accepted parameter names from a tool's input Pydantic model."""
    tool = tool_manager.get_tool(tool_name)
    if not tool:
        return []
    try:
        hints = get_type_hints(tool.fn)
    except Exception:
        return []
    for name, param_type in hints.items():
        if name == "return":
            continue
        if isinstance(param_type, type) and hasattr(param_type, "model_fields"):
            return list(param_type.model_fields.keys())
    return []


def _friendly_validation_message(
    tool_name: str,
    exc: PydanticValidationError,
    tool_manager: Any,
) -> str:
    """Convert a raw pydantic ValidationError into a user-friendly message."""
    errors = exc.errors()

    extra_fields: list[str] = []
    other_messages: list[str] = []

    for err in errors:
        loc_parts = [str(p) for p in err.get("loc", ()) if p != "params"]
        loc_str = ".".join(loc_parts) if loc_parts else "input"
        if err.get("type") == "extra_forbidden":
            extra_fields.append(loc_str)
        else:
            other_messages.append(f"{loc_str}: {err['msg']}")

    accepted = _get_accepted_params(tool_name, tool_manager)
    accepted_str = f" Accepted parameters: {accepted}." if accepted else ""

    if extra_fields and not other_messages:
        parts = [f"Invalid parameter(s): {extra_fields}."]
        if "fields" in extra_fields:
            parts.append(
                "This tool does not expose a 'fields' parameter;"
                " field selection is managed internally."
            )
        parts.append(accepted_str.strip())
        return " ".join(p for p in parts if p)

    if other_messages and not extra_fields:
        return f"Validation error: {'; '.join(other_messages)}.{accepted_str}"

    all_msgs: list[str] = []
    # Reaching here means both lists are non-empty (the single-bucket cases
    # returned above), so ``extra_fields`` is always truthy; the False arm is
    # unreachable defensive code.
    if extra_fields:  # pragma: no branch
        all_msgs.append(f"Invalid parameter(s): {extra_fields}")
        if "fields" in extra_fields:
            all_msgs.append(
                "This tool does not expose a 'fields' parameter;"
                " field selection is managed internally"
            )
    all_msgs.extend(other_messages)
    return f"Validation error: {'; '.join(all_msgs)}.{accepted_str}"


class _S2FastMCP(FastMCP):
    """FastMCP subclass that intercepts pydantic input-validation errors."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # FastMCP leaves the low-level server's version unset, so the MCP
        # ``initialize`` handshake would otherwise advertise the bundled SDK's
        # version. Pin it to our package version instead.
        self._mcp_server.version = __version__

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> Sequence[ContentBlock] | dict[str, Any]:
        try:
            return await super().call_tool(name, arguments)
        except ToolError as e:
            if isinstance(e.__cause__, PydanticValidationError):
                raise ToolError(
                    _friendly_validation_message(name, e.__cause__, self._tool_manager)
                ) from e.__cause__
            raise


mcp = _S2FastMCP(
    "semantic_scholar_mcp",
    instructions="""
    Semantic Scholar MCP Server - search, retrieve, and analyze 200M+ academic
    papers from the Semantic Scholar corpus.

    Tool selection: semantic_scholar_search_papers for keyword search;
    semantic_scholar_match_paper to resolve one known title;
    semantic_scholar_get_paper for full details on one paper;
    semantic_scholar_bulk_search for sorted or very large result sets;
    semantic_scholar_bulk_papers / semantic_scholar_author_batch to fetch many
    records in one call; semantic_scholar_snippet_search to search inside paper
    full text; semantic_scholar_recommendations (one seed paper) or
    semantic_scholar_multi_recommend (several positive/negative examples) for
    similar-paper discovery; semantic_scholar_search_authors,
    semantic_scholar_get_author, and semantic_scholar_paper_authors for author
    profiles; semantic_scholar_export_citation for upstream-generated
    BibTeX (bibliographic metadata not independently verified);
    semantic_scholar_status for connectivity and rate-tier checks.

    Paper IDs accept: 40-char S2 hex ID, DOI:..., ARXIV:..., PMID:...,
    CorpusId:..., ACL:..., URL:... All tools are read-only. Client-side
    throttling follows Semantic Scholar's assigned API-key quota; introductory
    keys default to a conservative 1.1 seconds between requests.

    Created by Santiago Maniches (TOPOLOGICA LLC - https://topologica.ai).
    """,
    lifespan=_lifespan,
)


def _annotations(title: str) -> ToolAnnotations:
    """Annotations shared by every tool: read-only, idempotent lookups."""
    return ToolAnnotations(title=title, readOnlyHint=True, idempotentHint=True, openWorldHint=True)


async def _gather_or_cancel(coros: Sequence[Awaitable[Any]]) -> list[Any]:
    """Run ``coros`` concurrently; if any fails, cancel the rest before re-raising.

    ``asyncio.gather`` propagates the first exception but leaves its sibling
    tasks running. For the citation/reference fan-out that meant a failed
    direction returned an error to the caller while the other direction still
    went out on the wire afterwards — an orphaned request that consumed a
    rate-limit slot and whose result (or error) nobody observed.
    """
    tasks = [asyncio.ensure_future(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        # Drain so no sibling is still in flight when the error surfaces.
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _required_provider_items(
    response: Any, field: str, endpoint: str, *, identity_field: str | None = None
) -> list[dict[str, Any]]:
    """Reject unusable result pages and unattributable counted search records."""
    if not isinstance(response, dict):
        raise ToolError(f"Invalid Semantic Scholar {endpoint} response: expected JSON object")
    items = response.get(field)
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ToolError(f"Invalid Semantic Scholar {endpoint} response: expected a list of {field}")
    if identity_field is not None:
        for item in items:
            value = item.get(identity_field)
            if not isinstance(value, str) or not value.strip():
                raise ToolError(
                    f"Invalid Semantic Scholar {endpoint} response: missing valid {identity_field}"
                )
    return items


def _required_provider_total(response: Any, endpoint: str) -> int:
    """A missing or malformed count is unknown, never evidence for zero."""
    if not isinstance(response, dict):
        raise ToolError(f"Invalid Semantic Scholar {endpoint} response: expected JSON object")
    total = response.get("total")
    if type(total) is not int or total < 0:
        raise ToolError(f"Invalid Semantic Scholar {endpoint} response: missing valid total")
    return total


def _citation_count_text(paper: dict[str, Any]) -> str:
    """Distinguish an omitted provider count from an explicit zero."""
    count = paper.get("citationCount")
    return str(count) if count is not None else "N/A"


# ═══════════════════════════════════════════════════════════════════════════════
# MCP TOOLS
# ═══════════════════════════════════════════════════════════════════════════════


@mcp.tool(
    name="semantic_scholar_search_papers",
    annotations=_annotations("Search Papers"),
    structured_output=False,
)
async def search_papers(params: PaperSearchInput) -> str:
    """Search for academic papers.

    Relevance-ranked plain-text search over 200M+ papers, with year,
    field-of-study, publication-type, open-access, and citation-count filters.
    The query is sent unchanged; boolean and quoted-phrase syntax is
    documented only for semantic_scholar_bulk_search. Page with
    offset/limit (max 100 per call). For sorted or very large result sets
    use semantic_scholar_bulk_search; to search inside paper full text use
    semantic_scholar_snippet_search; to resolve one known title use
    semantic_scholar_match_paper. Returns Markdown by default,
    response_format='json' for raw JSON.
    """
    logger.info("Searching: %s", params.query)

    api_params: dict[str, Any] = {
        "query": params.query,
        "offset": params.offset,
        "limit": params.limit,
        "fields": ",".join(PAPER_SEARCH_FIELDS),
    }
    if params.year:
        api_params["year"] = params.year
    if params.fields_of_study:
        api_params["fieldsOfStudy"] = ",".join(params.fields_of_study)
    if params.publication_types:
        api_params["publicationTypes"] = ",".join(params.publication_types)
    if params.open_access_only:
        api_params["openAccessPdf"] = ""
    if params.min_citation_count:
        api_params["minCitationCount"] = params.min_citation_count

    try:
        response = await make_request(
            "GET", "paper/search", params=api_params, api_key=params.api_key
        )
        total = _required_provider_total(response, "paper/search")
        papers = _required_provider_items(
            response, "data", "paper/search", identity_field="paperId"
        )
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"query": params.query, "total": total, "papers": papers}, indent=2)

    lines = [
        f'## Search Results: "{params.query}"',
        f"**Found:** {total} papers (showing {params.offset + 1}-{params.offset + len(papers)})",
        "",
    ]
    for paper in papers:
        lines.append(format_paper_markdown(paper))
    if total > params.offset + len(papers):
        lines.append(f"*Use offset={params.offset + params.limit} to see more results*")
    return "\n".join(lines)


def _require_paper_record_identity(paper: Any, requested_id: str) -> dict[str, Any]:
    """Verify that the returned S2 record is bound to the exact requested identifier.

    A nonempty paperId is insufficient for DOI/arXiv/PMID/ACL/CorpusId/URL
    lookups: their alias must also be established by a returned provider field.
    Unknown/missing alias evidence fails closed rather than poisoning the cache.
    """
    if not isinstance(paper, dict):
        raise ToolError("Unexpected response format from Semantic Scholar API")
    paper_id = paper.get("paperId")
    if not isinstance(paper_id, str) or not paper_id.strip():
        raise ToolError("Unexpected paper response: missing paperId")

    requested = requested_id.strip()
    canonical = len(requested) == 40 and all(char in "0123456789abcdefABCDEF" for char in requested)
    if canonical:
        if paper_id.lower() != requested.lower():
            raise ToolError(
                "Paper identity mismatch: returned paperId differs from requested S2 ID"
            )
        return paper

    kind, _, requested_value = requested.partition(":")
    kind = kind.upper()
    external = paper.get("externalIds")
    identifiers = external if isinstance(external, dict) else {}

    def external_matches(key: str, value: str) -> bool:
        observed = identifiers.get(key)
        return (
            isinstance(observed, str)
            and bool(observed.strip())
            and observed.strip().casefold() == value.strip().casefold()
        )

    def corpus_matches(value: str) -> bool:
        observed = paper.get("corpusId")
        if observed is None:
            observed = identifiers.get("CorpusId")
        return (
            value.isascii()
            and value.isdecimal()
            and isinstance(observed, (str, int))
            and not isinstance(observed, bool)
            and str(observed).isascii()
            and str(observed).isdecimal()
            and int(observed) == int(value)
        )

    def arxiv_base(value: str) -> str:
        raw_id = value.removesuffix(".pdf")
        base, marker, version = raw_id.rpartition("v")
        if marker and version.isascii() and version.isdecimal():
            return base
        return raw_id

    if kind == "CORPUSID":
        matched = corpus_matches(requested_value)
    elif kind == "ARXIV":
        matched = external_matches("ArXiv", arxiv_base(requested_value))
    elif kind in {"DOI", "PMID", "ACL"}:
        field = {"DOI": "DOI", "PMID": "PubMed", "ACL": "ACL"}[kind]
        matched = external_matches(field, requested_value)
    elif kind == "URL":
        # S2 resolves aliases from multiple sites but reports only its own
        # canonical URL. Compare verifiable ID-bearing URLs; reject others.
        try:
            parsed = urlsplit(requested_value)
            host = (parsed.hostname or "").lower()
        except ValueError as exc:
            raise ToolError("Paper identity mismatch: invalid URL alias") from exc
        path = parsed.path.rstrip("/")
        tail = path.rsplit("/", 1)[-1]
        matched = False
        if parsed.scheme == "https":
            if host in {"semanticscholar.org", "www.semanticscholar.org"}:
                # URL equality alone is not identity: verify the embedded ID.
                matched = (
                    "/paper/" in path
                    and len(tail) == 40
                    and all(c in "0123456789abcdefABCDEF" for c in tail)
                    and tail.lower() == paper_id.lower()
                )
            elif host in {"arxiv.org", "www.arxiv.org"} and (
                path.startswith("/abs/") or path.startswith("/pdf/")
            ):
                arxiv_id = (
                    path.split("/abs/", 1)[1]
                    if path.startswith("/abs/")
                    else path.split("/pdf/", 1)[1]
                )
                matched = external_matches("ArXiv", arxiv_base(arxiv_id))
            elif host in {"aclanthology.org", "www.aclweb.org", "aclweb.org"}:
                matched = external_matches("ACL", tail)
            elif host in {"dl.acm.org", "www.acm.org", "acm.org"} and "/doi/" in path:
                matched = external_matches("DOI", path.split("/doi/", 1)[1])
            elif host in {"doi.org", "www.doi.org"}:
                matched = external_matches("DOI", path.lstrip("/"))
            elif host == "pubmed.ncbi.nlm.nih.gov":
                matched = external_matches("PubMed", tail)
            elif host in {"www.biorxiv.org", "biorxiv.org"} and path.startswith("/content/"):
                doi = path[len("/content/") :].removesuffix(".full.pdf").removesuffix(".full")
                base, marker, version = doi.rpartition("v")
                if marker and version.isascii() and version.isdecimal():
                    doi = base
                matched = external_matches("DOI", doi)
    else:
        raise ToolError("Paper identity mismatch: unsupported identifier kind")

    if not matched:
        raise ToolError("Paper identity mismatch: returned record does not bind requested alias")
    return paper


@mcp.tool(
    name="semantic_scholar_get_paper",
    annotations=_annotations("Get Paper Details"),
    structured_output=False,
)
async def get_paper_details(params: PaperDetailsInput) -> str:
    """Get paper details. Accepts: S2 ID, DOI:xxx, ARXIV:xxx, PMID:xxx, CorpusId:xxx

    Returns title, abstract, authors, venue, year, citation counts, TLDR,
    and open-access PDF link for one paper, e.g. paper_id='ARXIV:1706.03762'.
    Set include_citations / include_references to also list citing and
    referenced papers (fetched in parallel, 1-100 per page each). Paginate
    the two directions independently with citations_offset/references_offset;
    JSON output exposes citations_page.next and references_page.next.
    Results are cached
    in memory for 5 minutes; an unknown ID raises a not-found error. Client-side
    requests use a 1.0-second unkeyed interval and a conservative 1.1-second
    authenticated default; explicitly higher S2-assigned quotas can be configured.
    429/502/503 responses retry automatically with backoff. Returns
    Markdown by default, response_format='json' for raw JSON. To fetch many
    papers at once use semantic_scholar_bulk_papers.
    """
    logger.info("Getting paper: %s", params.paper_id)

    try:
        validate_paper_id(params.paper_id)

        cache_key = f"paper:{params.paper_id}"
        paper = cache_get(cache_key)
        if paper is None:
            paper = await make_request(
                "GET",
                f"paper/{params.paper_id}",
                params={"fields": ",".join(PAPER_DETAIL_FIELDS)},
                api_key=params.api_key,
            )
            paper = _require_paper_record_identity(paper, params.paper_id)
            cache_set(cache_key, paper)
        else:
            paper = _require_paper_record_identity(paper, params.paper_id)

        result: dict[str, Any] = {"paper": paper}

        # Fetch citations and references in parallel when both requested.
        sub_tasks: dict[str, Any] = {}
        if params.include_citations:
            sub_tasks["citations"] = make_request(
                "GET",
                f"paper/{params.paper_id}/citations",
                params={
                    "fields": ",".join(PAPER_SEARCH_FIELDS_LITE),
                    "limit": params.citations_limit,
                    "offset": params.citations_offset,
                },
                api_key=params.api_key,
            )
        if params.include_references:
            sub_tasks["references"] = make_request(
                "GET",
                f"paper/{params.paper_id}/references",
                params={
                    "fields": ",".join(PAPER_SEARCH_FIELDS_LITE),
                    "limit": params.references_limit,
                    "offset": params.references_offset,
                },
                api_key=params.api_key,
            )
        if sub_tasks:
            keys = list(sub_tasks.keys())
            responses = await _gather_or_cancel(list(sub_tasks.values()))
            for key, resp in zip(keys, responses, strict=True):
                requested_offset = (
                    params.citations_offset if key == "citations" else params.references_offset
                )
                result[key] = _required_provider_items(resp, "data", f"paper/{key}")
                result[f"{key}_page"] = {
                    "offset": requested_offset,
                    "next": resp.get("next"),
                }
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps(result, indent=2)

    lines = ["## Paper Details", "", format_paper_markdown(paper)]
    if result.get("citations"):
        lines.extend(["---", f"### Citing Papers ({len(result['citations'])} shown)", ""])
        for c in result["citations"]:
            p = c.get("citingPaper", {})
            if p:
                lines.append(
                    f"- **{p.get('title', '?')}** ({p.get('year', '')}) "
                    f"- {_citation_count_text(p)} citations"
                )
    if result.get("citations_page", {}).get("next") is not None:
        lines.append(
            f"*More citing papers: pass citations_offset={result['citations_page']['next']}*"
        )
    if result.get("references"):
        lines.extend(["---", f"### References ({len(result['references'])} shown)", ""])
        for r in result["references"]:
            p = r.get("citedPaper", {})
            if p:
                lines.append(
                    f"- **{p.get('title', '?')}** ({p.get('year', '')}) "
                    f"- {_citation_count_text(p)} citations"
                )
    if result.get("references_page", {}).get("next") is not None:
        lines.append(
            f"*More referenced papers: pass references_offset={result['references_page']['next']}*"
        )
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_search_authors",
    annotations=_annotations("Search Authors"),
    structured_output=False,
)
async def search_authors(params: AuthorSearchInput) -> str:
    """Search for academic authors by name.

    Example: query='Yoshua Bengio'. Several distinct researchers can share a
    name, so confirm identity with semantic_scholar_get_author (affiliations,
    h-index, publications) before attributing work; to list the authors of a
    specific paper use semantic_scholar_paper_authors instead. Page with
    offset/limit (max 100 per call, default 10). Returns Markdown by default,
    response_format='json' for raw JSON.
    """
    logger.info("Searching authors: %s", params.query)

    try:
        response = await make_request(
            "GET",
            "author/search",
            params={
                "query": params.query,
                "offset": params.offset,
                "limit": params.limit,
                "fields": ",".join(AUTHOR_FIELDS),
            },
            api_key=params.api_key,
        )
        total = _required_provider_total(response, "author/search")
        authors = _required_provider_items(
            response, "data", "author/search", identity_field="authorId"
        )
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"query": params.query, "total": total, "authors": authors}, indent=2)

    lines = [f'## Author Search: "{params.query}"', f"**Found:** {total} authors", ""]
    for author in authors:
        lines.append(format_author_markdown(author))
    return "\n".join(lines)


def _require_author_record_identity(author: Any, requested_id: str) -> dict[str, Any]:
    """Only associate an upstream author record with the requested numeric S2 ID."""
    if not isinstance(author, dict):
        raise ToolError("Unexpected response format from Semantic Scholar API")
    author_id = author.get("authorId")
    if not isinstance(author_id, str) or not author_id.isascii() or not author_id.isdecimal():
        raise ToolError("Unexpected author response: missing or invalid authorId")
    expected = requested_id.strip().lstrip("0") or "0"
    actual = author_id.lstrip("0") or "0"
    if expected != actual:
        raise ToolError("Author identity mismatch: returned authorId differs from request")
    return author


@mcp.tool(
    name="semantic_scholar_get_author",
    annotations=_annotations("Get Author Profile"),
    structured_output=False,
)
async def get_author_details(params: AuthorDetailsInput) -> str:
    """Get author profile with optional publications list."""
    logger.info("Getting author: %s", params.author_id)

    try:
        validate_author_id(params.author_id)
        cache_key = f"author:{params.author_id}"
        author = cache_get(cache_key)
        if author is None:
            author = await make_request(
                "GET",
                f"author/{params.author_id}",
                params={"fields": ",".join(AUTHOR_FIELDS)},
                api_key=params.api_key,
            )
            author = _require_author_record_identity(author, params.author_id)
            cache_set(cache_key, author)
        else:
            author = _require_author_record_identity(author, params.author_id)

        result: dict[str, Any] = {"author": author}

        if params.include_papers:
            papers = await make_request(
                "GET",
                f"author/{params.author_id}/papers",
                params={"fields": ",".join(PAPER_SEARCH_FIELDS_LITE), "limit": params.papers_limit},
                api_key=params.api_key,
            )
            result["papers"] = _required_provider_items(papers, "data", "author/papers")
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps(result, indent=2)

    lines = ["## Author Profile", "", format_author_markdown(author)]
    if result.get("papers"):
        lines.extend(["---", f"### Publications ({len(result['papers'])} shown)", ""])
        for p in result["papers"]:
            lines.append(
                f"- **{p.get('title', '?')}** ({p.get('year', '')}) "
                f"- {_citation_count_text(p)} citations"
            )
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_recommendations",
    annotations=_annotations("Recommend Similar Papers"),
    structured_output=False,
)
async def get_recommendations(params: PaperRecommendationsInput) -> str:
    """Get paper recommendations based on a seed paper.

    Provide one paper you already know (e.g. paper_id='ARXIV:1706.03762') and
    receive up to `limit` similar papers. from_pool picks the candidate pool:
    'recent' (default, recently published papers from all fields) or 'all-cs'
    (computer-science papers of any age). When steering with several positive
    or negative examples, use semantic_scholar_multi_recommend instead. An
    unknown seed ID raises a not-found error. Client-side requests use a
    1.0-second unkeyed interval and a conservative 1.1-second authenticated
    default; explicitly higher S2-assigned quotas can be configured. 429/502/503
    responses retry automatically with backoff. Returns Markdown by default,
    response_format='json' for raw JSON.
    """
    logger.info("Recommendations for: %s", params.paper_id)

    try:
        validate_paper_id(params.paper_id)
        response = await make_request(
            "GET",
            f"papers/forpaper/{params.paper_id}",
            params={
                "fields": ",".join(PAPER_SEARCH_FIELDS_LITE),
                "limit": params.limit,
                "from": params.from_pool,
            },
            api_key=params.api_key,
            base_url=RECOMMENDATIONS_BASE,
        )
        papers = _required_provider_items(response, "recommendedPapers", "recommendations")
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"seed": params.paper_id, "recommendations": papers}, indent=2)

    lines = ["## Recommendations", f"**Seed:** {params.paper_id}", f"**Found:** {len(papers)}", ""]
    for paper in papers:
        lines.append(format_paper_markdown(paper))
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_bulk_papers",
    annotations=_annotations("Get Papers in Bulk"),
    structured_output=False,
)
async def get_bulk_papers(params: BulkPaperInput) -> str:
    """Retrieve multiple papers in a single request (max 500)."""
    logger.info("Bulk retrieval: %d papers", len(params.paper_ids))

    invalid_ids = [pid for pid in params.paper_ids if not is_valid_paper_id(pid)]
    if invalid_ids:
        msg = f"Invalid paper ID format(s): {', '.join(invalid_ids[:10])}"
        if len(invalid_ids) > 10:
            msg += f" ... +{len(invalid_ids) - 10} more"
        raise ToolError(msg)

    try:
        response = await make_request(
            "POST",
            "paper/batch",
            params={"fields": ",".join(PAPER_SEARCH_FIELDS)},
            json_body={"ids": params.paper_ids},
            api_key=params.api_key,
        )
        papers = response if isinstance(response, list) else response.get("data", [])
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    # The batch endpoint contract is positional. A truncated or malformed
    # response cannot establish which requested IDs were absent; fail closed
    # rather than silently losing records or misattributing a paper.
    if not isinstance(papers, list) or len(papers) != len(params.paper_ids):
        received = len(papers) if isinstance(papers, list) else "unknown"
        raise ToolError(
            f"Incomplete bulk response: requested {len(params.paper_ids)} "
            f"paper IDs, received {received} positions."
        )

    # Null entries == not-found IDs; track and surface them so users can react.
    succeeded = [p for p in papers if p]
    failed_indices = [i for i, p in enumerate(papers) if not p]
    failed_ids = [params.paper_ids[i] for i in failed_indices if i < len(params.paper_ids)]

    if failed_ids:
        logger.warning("Bulk retrieval: %d papers not found: %s", len(failed_ids), failed_ids[:10])

    if params.response_format == ResponseFormat.JSON:
        result = {
            "requested": len(params.paper_ids),
            "retrieved": len(succeeded),
            "papers": succeeded,
        }
        if failed_ids:
            result["not_found"] = failed_ids
        return json.dumps(result, indent=2)

    lines = [
        "## Bulk Retrieval",
        f"**Requested:** {len(params.paper_ids)} | **Retrieved:** {len(succeeded)}",
        "",
    ]
    if failed_ids:
        display_ids = failed_ids[:20]
        lines.append(f"**Not found ({len(failed_ids)}):** {', '.join(display_ids)}")
        if len(failed_ids) > 20:
            lines[-1] += f" ... +{len(failed_ids) - 20} more"
        lines.append("")
    for paper in succeeded:
        lines.append(format_paper_markdown(paper))
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_bulk_search",
    annotations=_annotations("Bulk Paper Search"),
    structured_output=False,
)
async def bulk_search(params: BulkSearchInput) -> str:
    """Search papers with sorting and cursor-based pagination for large result sets.

    Unlike regular search, supports sorting (e.g., by citation count), boolean
    query syntax, and returns a continuation token for paging through all
    results. The observed endpoint ignores ``limit`` and may return up to 1000
    papers per page; the full page is returned so no row is skipped.
    """
    logger.info("Bulk searching: %s", params.query)

    api_params: dict[str, Any] = {
        "query": params.query,
        "limit": params.limit,
        "fields": ",".join(PAPER_BULK_SEARCH_FIELDS),
    }
    if params.sort:
        api_params["sort"] = params.sort
    if params.token:
        api_params["token"] = params.token
    if params.year:
        api_params["year"] = params.year
    if params.fields_of_study:
        api_params["fieldsOfStudy"] = ",".join(params.fields_of_study)
    if params.publication_types:
        api_params["publicationTypes"] = ",".join(params.publication_types)
    if params.min_citation_count:
        api_params["minCitationCount"] = params.min_citation_count

    try:
        response = await make_request(
            "GET", "paper/search/bulk", params=api_params, api_key=params.api_key
        )
        total = _required_provider_total(response, "paper/search/bulk")
        papers = _required_provider_items(
            response, "data", "paper/search/bulk", identity_field="paperId"
        )
        token = cast(dict[str, Any], response).get("token")
        if token is not None and not isinstance(token, str):
            raise ToolError("Invalid Semantic Scholar bulk-search continuation token")
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        result: dict[str, Any] = {"query": params.query, "total": total, "papers": papers}
        if token:
            result["token"] = token
        return json.dumps(result, indent=2)

    lines = [
        f'## Bulk Search: "{params.query}"',
        f"**Found:** {total} papers (showing {len(papers)})",
        "",
    ]
    for paper in papers:
        lines.append(format_paper_markdown(paper))
    if token:
        lines.append(f"*Next page token: `{token}`*")
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_export_citation",
    annotations=_annotations("Export BibTeX Citation"),
    structured_output=False,
)
async def export_citation(params: CitationExportInput) -> str:
    """Export a paper's Semantic Scholar-generated BibTeX entry verbatim.

    The upstream entry is not independently validated or corrected. DOI,
    authors, titles, venues, and other metadata may be missing or inaccurate;
    verify against authoritative bibliographic records before publication.

    Use once you have a paper ID (from semantic_scholar_search_papers or
    semantic_scholar_match_paper), e.g. paper_id='DOI:10.18653/v1/N18-3011'.
    Returns the BibTeX entry as plain text - there is no response_format
    option. Raises an error for an unknown ID, a paper without citation data,
    or any format other than 'bibtex'.
    """
    logger.info("Exporting citation for: %s", params.paper_id)

    try:
        validate_paper_id(params.paper_id)

        # Check cache first (paper-detail fetch already includes citationStyles).
        cache_key = f"paper:{params.paper_id}"
        paper = cache_get(cache_key)
        if paper is None:
            paper = await make_request(
                "GET",
                f"paper/{params.paper_id}",
                params={"fields": "paperId,corpusId,externalIds,url,title,citationStyles"},
                api_key=params.api_key,
            )

        paper = _require_paper_record_identity(paper, params.paper_id)
        citation_styles = paper.get("citationStyles") or {}
        fmt = params.format.lower()

        if fmt != "bibtex":
            raise ToolError(f"Unsupported citation format: '{fmt}'. Supported: bibtex")

        citation = citation_styles.get("bibtex")
        if not citation:
            title = paper.get("title", params.paper_id)
            raise ToolError(f"No BibTeX citation available for '{title}'")

        return str(citation)

    except SemanticScholarError as e:
        raise ToolError(str(e)) from e


@mcp.tool(
    name="semantic_scholar_match_paper",
    annotations=_annotations("Match Paper by Title"),
    structured_output=False,
)
async def match_paper(params: PaperMatchInput) -> str:
    """Find the closest title match; preserve S2's unscaled numeric matchScore."""
    logger.info("Matching paper: %s", params.query)

    try:
        response = await make_request(
            "GET",
            "paper/search/match",
            params={"query": params.query, "fields": ",".join(PAPER_SEARCH_FIELDS)},
            api_key=params.api_key,
        )
        papers = _required_provider_items(
            response, "data", "paper/search/match", identity_field="paperId"
        )
    except NotFoundError:
        # /paper/search/match answers "Title match not found" with HTTP 404;
        # that is the endpoint's documented no-match, not an ID error.
        papers = []
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if not papers:
        return "No matching paper found."

    paper = papers[0]
    match_score = paper.get("matchScore")
    if isinstance(match_score, bool) or not isinstance(match_score, (int, float)):
        raise ToolError("Invalid Semantic Scholar paper match: missing or invalid matchScore")
    try:
        finite_score = math.isfinite(float(match_score))
    except OverflowError:
        finite_score = False
    if not finite_score:
        raise ToolError("Invalid Semantic Scholar paper match: missing or invalid matchScore")

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"matchScore": match_score, "paper": paper}, indent=2)

    lines = [
        "## Paper Match",
        f"**Match Score:** {match_score:.1f}",
        "",
        format_paper_markdown(paper),
    ]
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_paper_authors",
    annotations=_annotations("Get a Paper's Authors"),
    structured_output=False,
)
async def get_paper_authors(params: PaperAuthorsInput) -> str:
    """Get full author profiles for a paper's authors.

    Unlike the abbreviated author list embedded in semantic_scholar_get_paper
    results, this returns each author's complete profile - affiliations,
    h-index, paper and citation counts - plus author IDs usable with
    semantic_scholar_get_author. Example: paper_id='DOI:10.18653/v1/N18-3011'.
    Authors are returned in listed order (limit 1-1000, default 100). Returns
    Markdown by default, response_format='json' for raw JSON.
    """
    logger.info("Getting authors for paper: %s", params.paper_id)

    try:
        validate_paper_id(params.paper_id)
        response = await make_request(
            "GET",
            f"paper/{params.paper_id}/authors",
            params={"fields": ",".join(AUTHOR_FIELDS), "limit": params.limit},
            api_key=params.api_key,
        )
        authors = _required_provider_items(response, "data", "paper/authors")
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"paper_id": params.paper_id, "authors": authors}, indent=2)

    lines = [f"## Authors of {params.paper_id}", f"**Found:** {len(authors)} authors", ""]
    for author in authors:
        lines.append(format_author_markdown(author))
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_author_batch",
    annotations=_annotations("Get Authors in Bulk"),
    structured_output=False,
)
async def get_author_batch(params: AuthorBatchInput) -> str:
    """Retrieve multiple authors in a single request (max 1000)."""
    logger.info("Batch author retrieval: %d authors", len(params.author_ids))

    try:
        for author_id in params.author_ids:
            validate_author_id(author_id)
        response = await make_request(
            "POST",
            "author/batch",
            params={"fields": ",".join(AUTHOR_FIELDS)},
            json_body={"ids": params.author_ids},
            api_key=params.api_key,
        )
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    # The author/batch API returns one positional item per requested ID;
    # missing authors are explicit nulls. A malformed/truncated response
    # cannot establish which identities were actually retrieved.
    if not isinstance(response, list) or len(response) != len(params.author_ids):
        received = len(response) if isinstance(response, list) else "unknown"
        raise ToolError(
            f"Invalid author batch response: requested {len(params.author_ids)} "
            f"IDs, received {received} positions"
        )

    for requested_id, author in zip(params.author_ids, response, strict=True):
        if author is None:
            continue
        if not isinstance(author, dict):
            raise ToolError("Invalid author batch response: expected author object or null")
        returned_id = author.get("authorId")
        normalized_id = requested_id.strip().lstrip("0")
        if (
            not isinstance(returned_id, str)
            or not returned_id.isascii()
            or not returned_id.isdecimal()
            or returned_id.lstrip("0") != normalized_id
        ):
            raise ToolError(
                "Author batch response identity mismatch: returned authorId "
                "does not match the requested position"
            )

    authors = response
    succeeded = [a for a in authors if a]
    failed_indices = [i for i, a in enumerate(authors) if a is None]
    failed_ids = [params.author_ids[i] for i in failed_indices]

    if params.response_format == ResponseFormat.JSON:
        result: dict[str, Any] = {
            "requested": len(params.author_ids),
            "retrieved": len(succeeded),
            "authors": succeeded,
        }
        if failed_ids:
            result["not_found"] = failed_ids
        return json.dumps(result, indent=2)

    lines = [
        "## Batch Author Retrieval",
        f"**Requested:** {len(params.author_ids)} | **Retrieved:** {len(succeeded)}",
        "",
    ]
    if failed_ids:
        lines.append(f"**Not found ({len(failed_ids)}):** {', '.join(failed_ids[:20])}")
        lines.append("")
    for author in succeeded:
        lines.append(format_author_markdown(author))
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_multi_recommend",
    annotations=_annotations("Multi-Seed Recommendations"),
    structured_output=False,
)
async def multi_recommend(params: MultiRecommendInput) -> str:
    """Get recommendations using multiple positive and negative example papers.

    Use instead of semantic_scholar_recommendations when steering with more
    than one example: results resemble positive_paper_ids and are pushed away
    from negative_paper_ids. Example:
    positive_paper_ids=['ARXIV:1706.03762', 'DOI:10.18653/v1/N19-1423'],
    negative_paper_ids=['ARXIV:1409.0473']. Accepts 1-100 positive and up to
    100 negative IDs in any supported paper-ID format; malformed IDs raise an
    error before any request is made. Returns up to `limit` (1-500, default
    10) papers, Markdown by default or response_format='json' for raw JSON.
    """
    logger.info(
        "Multi-recommend: %d positive, %d negative",
        len(params.positive_paper_ids),
        len(params.negative_paper_ids),
    )

    all_ids = params.positive_paper_ids + params.negative_paper_ids
    invalid_ids = [pid for pid in all_ids if not is_valid_paper_id(pid)]
    if invalid_ids:
        raise ToolError(f"Invalid paper ID format(s): {', '.join(invalid_ids[:10])}")

    try:
        response = await make_request(
            "POST",
            "papers/",
            params={"fields": ",".join(PAPER_SEARCH_FIELDS_LITE), "limit": params.limit},
            json_body={
                "positivePaperIds": params.positive_paper_ids,
                "negativePaperIds": params.negative_paper_ids,
            },
            api_key=params.api_key,
            base_url=RECOMMENDATIONS_BASE,
        )
        papers = _required_provider_items(response, "recommendedPapers", "multi-recommendations")
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps(
            {
                "positive": params.positive_paper_ids,
                "negative": params.negative_paper_ids,
                "recommendations": papers,
            },
            indent=2,
        )

    lines = [
        "## Multi-Paper Recommendations",
        f"**Positive seeds:** {len(params.positive_paper_ids)}",
        f"**Negative seeds:** {len(params.negative_paper_ids)}",
        f"**Found:** {len(papers)}",
        "",
    ]
    for paper in papers:
        lines.append(format_paper_markdown(paper))
    return "\n".join(lines)


def _check_snippet_paper_filter(paper_ids: list[str]) -> None:
    """Refuse a paper filter that snippet search would not apply as asked.

    An ID in no accepted format is not sent, as in the bulk tools. An ID that
    holds a comma, which a DOI or a URL can, would reach the endpoint as two
    IDs inside its one comma-separated value.
    """
    invalid = [pid for pid in paper_ids if not is_valid_paper_id(pid)]
    if invalid:
        message = f"Invalid paper ID format(s): {', '.join(invalid[:10])}"
        if len(invalid) > 10:
            message += f" ... +{len(invalid) - 10} more"
        raise ToolError(message)
    with_comma = [pid for pid in paper_ids if "," in pid]
    if with_comma:
        raise ToolError(
            "Snippet search takes its paper IDs as one comma-separated value, so an ID "
            f"that contains a comma cannot be sent: {', '.join(with_comma[:10])}. Use the "
            "paper's 40-character S2 ID or its CorpusId instead."
        )


@mcp.tool(
    name="semantic_scholar_snippet_search",
    annotations=_annotations("Search Paper Full Text"),
    structured_output=False,
)
async def snippet_search(params: SnippetSearchInput) -> str:
    """Search within paper full text. Returns text snippets with context.

    ``paper_ids`` restricts the search to those papers. Every ID is checked
    before the request, in the formats the other paper tools accept, and an
    ID that contains a comma is refused: the endpoint takes the IDs as one
    comma-separated value, so it would read such an ID as two.

    Note: This endpoint is heavily rate-limited without an API key.
    """
    logger.info("Snippet search: %s", params.query)

    api_params: dict[str, Any] = {
        "query": params.query,
        "limit": params.limit,
        "fields": "snippet.text,snippet.snippetKind,snippet.section",
    }
    if params.paper_ids:
        _check_snippet_paper_filter(params.paper_ids)
        api_params["paperIds"] = ",".join(params.paper_ids)
    if params.year:
        api_params["year"] = params.year
    if params.fields_of_study:
        api_params["fieldsOfStudy"] = ",".join(params.fields_of_study)
    if params.min_citation_count:
        api_params["minCitationCount"] = params.min_citation_count

    try:
        response = await make_request(
            "GET", "snippet/search", params=api_params, api_key=params.api_key
        )
        results = _required_provider_items(response, "data", "snippet/search")
    except SemanticScholarError as e:
        raise ToolError(str(e)) from e

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"query": params.query, "results": results}, indent=2)

    lines = [f'## Snippet Search: "{params.query}"', f"**Found:** {len(results)} snippets", ""]
    for item in results:
        paper = item.get("paper", {})
        snippet = item.get("snippet", {})
        title = paper.get("title", "Unknown")
        section = snippet.get("section", "")
        text = snippet.get("text", "")
        lines.append(f"### {title}")
        if section:
            lines.append(f"**Section:** {section}")
        lines.append(f"> {text}")
        lines.append("")
    return "\n".join(lines)


@mcp.tool(
    name="semantic_scholar_status",
    annotations=_annotations("Server Status"),
    structured_output=False,
)
async def server_status() -> str:
    """Check server health, API connectivity, and key status."""
    # A key can come from the env var or, on the Streamable HTTP transport,
    # be bound to this request by the key-extraction middleware.
    has_key = bool(SEMANTIC_SCHOLAR_API_KEY or get_request_api_key())
    status: dict[str, Any] = {
        "server": "semantic-scholar-mcp",
        "version": __version__,
        "api_key_configured": has_key,
        "rate_tier": "authenticated" if has_key else "public",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        min_interval = get_min_request_interval(has_key)
    except SemanticScholarError as e:
        status.update(
            {
                "configuration_valid": False,
                "configuration_error": str(e),
                "api_reachable": None,
                "rate_limited": False,
                "retry_after": None,
            }
        )
        return json.dumps(status, indent=2)

    status.update(
        {
            "configuration_valid": True,
            "min_seconds_between_requests": min_interval,
            "effective_client_max_requests_per_second": round(1.0 / min_interval, 6),
        }
    )
    if not has_key:
        status["tip"] = (
            "An API key avoids the shared unauthenticated pool. Semantic Scholar "
            "currently assigns introductory keys a 1 request/second limit: "
            "https://www.semanticscholar.org/product/api"
        )
    try:
        # Route health check through make_request for retry/rate-limit protection.
        await make_request(
            "GET",
            "paper/search",
            params={"query": "test", "limit": 1, "fields": "paperId"},
        )
        status["api_reachable"] = True
        status["rate_limited"] = False
        status["retry_after"] = None
    except RateLimitError as e:
        # A 429 is a *response*: the API is reachable, it's just throttling us
        # (expected on the keyless public tier). Report that distinctly rather
        # than as an outage, so the health check stays accurate under load.
        # Surface retry_after (parsed from the Retry-After header in the client)
        # so clients and monitors know when they can safely resume.
        status["api_reachable"] = True
        status["rate_limited"] = True
        status["retry_after"] = e.retry_after
        status["note"] = str(e)
    except SemanticScholarError as e:
        status["api_reachable"] = False
        status["rate_limited"] = False
        status["retry_after"] = None
        status["error"] = str(e)
    except (httpx.HTTPError, OSError, RuntimeError) as e:
        status["api_reachable"] = False
        status["rate_limited"] = False
        status["retry_after"] = None
        status["error"] = str(e)

    return json.dumps(status, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════


def main(argv: Sequence[str] | None = None) -> None:
    """Run the MCP server over stdio (default) or Streamable HTTP.

    ``--transport http`` (or ``MCP_TRANSPORT=http``) serves the same FastMCP
    instance over the MCP Streamable HTTP transport for remote clients; see
    :mod:`semantic_scholar_mcp.transport` for the flag and env-var surface.
    """
    config = parse_transport_config(argv)
    if not SEMANTIC_SCHOLAR_API_KEY:
        logger.warning(
            "SEMANTIC_SCHOLAR_API_KEY not set. "
            "Using shared unauthenticated Semantic Scholar access with a local "
            "1 second minimum request interval. Get a free API key at "
            "https://www.semanticscholar.org/product/api"
        )
    if config.transport == "http":
        run_http(mcp, config, _lifespan)
    else:
        mcp.run()


# Run-as-script guard; main() is tested directly, so the guard is excluded.
if __name__ == "__main__":  # pragma: no cover
    main()


# Public surface for back-compat. Anything tests or downstream callers import
# from ``semantic_scholar_mcp.server`` is re-exported here so the modularization
# is invisible at the import boundary.
__all__ = [
    "AUTHOR_FIELDS",
    "MAX_RETRIES",
    "PAPER_BULK_SEARCH_FIELDS",
    "PAPER_DETAIL_FIELDS",
    "PAPER_SEARCH_FIELDS",
    "PAPER_SEARCH_FIELDS_LITE",
    "RECOMMENDATIONS_BASE",
    "RETRY_BACKOFF_BASE",
    "SEMANTIC_SCHOLAR_API_BASE",
    "SEMANTIC_SCHOLAR_API_KEY",
    "AuthenticationError",
    "AuthorBatchInput",
    "AuthorDetailsInput",
    "AuthorSearchInput",
    "BulkPaperInput",
    "BulkSearchInput",
    "CitationExportInput",
    "MultiRecommendInput",
    "NotFoundError",
    "PaperAuthorsInput",
    "PaperDetailsInput",
    "PaperMatchInput",
    "PaperRecommendationsInput",
    "PaperSearchInput",
    "RateLimitError",
    "ResponseFormat",
    "SemanticScholarError",
    "ServerError",
    "SnippetSearchInput",
    "ValidationError",
    "__version__",
    "_cache_clear",
    "_cache_get",
    "_cache_set",
    "_format_author_markdown",
    "_format_paper_markdown",
    "_get_headers",
    "_handle_error",
    "_is_valid_paper_id",
    "_make_request",
    "_validate_author_id",
    "_validate_paper_id",
    "bulk_search",
    "export_citation",
    "get_author_batch",
    "get_author_details",
    "get_bulk_papers",
    "get_paper_authors",
    "get_paper_details",
    "get_recommendations",
    "main",
    "match_paper",
    "mcp",
    "multi_recommend",
    "search_authors",
    "search_papers",
    "server_status",
    "snippet_search",
]
