"""Пошук джерел через SearXNG, OpenRouter або Вікіпедію."""

import asyncio
import httpx
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import UTC, datetime
from html import unescape
from threading import Lock
from time import monotonic
from asyncio import sleep
from typing import Iterator, Literal
from urllib.parse import urlencode, urlsplit
from .http_transport import send_json

from .constants import (
    DEFAULT_WEB_SEARCH_BACKEND,
    MAX_LATITUDE,
    MAX_LONGITUDE,
    MAX_SEARCH_SOURCES,
    MAX_SOURCE_SNIPPET_LENGTH,
    OPENROUTER_API_KEY_ENV,
    OPENROUTER_BASE_URL,
    OPENROUTER_SEARCH_ENGINE,
    OPENROUTER_SEARCH_MAX_TOKENS,
    OPENROUTER_SEARCH_MAX_TOOL_CALLS,
    OPENROUTER_SEARCH_MAX_USES,
    OPENROUTER_SEARCH_MODEL,
    OPENROUTER_SEARCH_TIMEOUT_SECONDS,
    SEARCH_QUERY_CORRECTIONS,
    SEARXNG_DEFAULT_PORT,
    SEARXNG_LOCAL_BASE_URL,
    SEARXNG_MIN_REQUEST_INTERVAL_SECONDS,
    SEARXNG_SEARCH_ENDPOINT,
    SEARXNG_TIMEOUT_SECONDS,
    UKRAINIAN_SEARCH_TERMS,
    WEB_SEARCH_SYSTEM_PROMPT,
    WIKIPEDIA_API_URL,
    WIKIPEDIA_DEFAULT_USER_AGENT,
    WIKIPEDIA_SEARCH_LIMIT,
    WIKIPEDIA_TIMEOUT_SECONDS,
)


WikipediaLanguage = Literal["uk", "en", "ru"]
type SearXNGCache = dict[tuple[str, str, str | None], dict]

_searxng_lock = Lock()
_searxng_next_request_at: float | None = None
_searxng_cache: ContextVar[SearXNGCache | None] = ContextVar("searxng_cache", default=None)


@contextmanager
def use_searxng_cache(cache: SearXNGCache) -> Iterator[None]:
    token = _searxng_cache.set(cache)
    try:
        yield
    finally:
        _searxng_cache.reset(token)


async def search_web(
    query: str,
    wikipedia_language: WikipediaLanguage | None = None,
    *,
    search_language: str | None = None,
) -> dict:
    query = " ".join(query.split())
    if wikipedia_language is not None:
        return await _wikipedia_search(query, wikipedia_language)
    corrections = SEARCH_QUERY_CORRECTIONS
    if search_language and search_language.partition("-")[0].lower() == "uk":
        corrections = corrections | UKRAINIAN_SEARCH_TERMS
    for term, correction in corrections.items():
        pattern = rf"(?<![\w./:@-]){re.escape(term)}\b(?![./@-]\w)"
        query = re.sub(pattern, correction, query, flags=re.IGNORECASE)
    provider = os.environ.get("WEB_SEARCH_BACKEND", "").strip().lower() or DEFAULT_WEB_SEARCH_BACKEND
    if provider == "searxng":
        return await _searxng_search(query, search_language)
    if provider == "openrouter":
        return await _openrouter_search(query)
    return {"status": "error", "message": "WEB_SEARCH_BACKEND має бути openrouter або searxng."}


async def _wikipedia_search(query: str, language: WikipediaLanguage) -> dict:
    params = urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 0,
        "gsrlimit": WIKIPEDIA_SEARCH_LIMIT,
        "prop": "coordinates|info",
        "coprimary": "primary",
        "inprop": "url",
        "format": "json",
        "formatversion": 2,
    })
    user_agent = os.environ.get("WIKIPEDIA_USER_AGENT", "").strip() or WIKIPEDIA_DEFAULT_USER_AGENT
    try:
        request = httpx.Request(
            "GET", f"{WIKIPEDIA_API_URL.format(language=language)}?{params}",
            headers={"User-Agent": user_agent, "Accept": "application/json"},
        )
        payload = await send_json(request, timeout=WIKIPEDIA_TIMEOUT_SECONDS)
        if "error" in payload or "errors" in payload:
            return {"status": "error", "message": "Вікіпедія відхилила пошук."}
        pages = payload.get("query", {}).get("pages", [])
        hits = []
        for page in sorted(pages, key=lambda item: item.get("index", 0)):
            coordinates = page.get("coordinates") or []
            if not coordinates or coordinates[0].get("globe", "earth") != "earth":
                continue
            latitude, longitude = coordinates[0]["lat"], coordinates[0]["lon"]
            if not (-MAX_LATITUDE <= latitude <= MAX_LATITUDE and -MAX_LONGITUDE <= longitude <= MAX_LONGITUDE):
                continue
            url = page["fullurl"]
            hits.append({
                "url": url,
                "title": page["title"],
                "coordinates": {"latitude": latitude, "longitude": longitude, "source_url": url},
            })
    except httpx.HTTPStatusError as error:
        return {"status": "error", "message": f"Вікіпедія відхилила пошук (HTTP {error.response.status_code})."}
    except (httpx.RequestError, OSError):
        return {"status": "error", "message": "Не вдалося з’єднатися з Вікіпедією."}
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"status": "error", "message": "Вікіпедія повернула некоректну відповідь."}
    if not hits:
        return {"status": "no_results", "message": "Вікіпедія не знайшла статті з координатами для цього запиту."}
    return _search_result(query, "wikipedia", hits)


async def _searxng_search(query: str, language: str | None) -> dict:
    port = os.environ.get("SEARXNG_PORT", "").strip() or SEARXNG_DEFAULT_PORT
    base_url = os.environ.get("SEARXNG_URL", "").strip() or SEARXNG_LOCAL_BASE_URL.format(port=port)
    cache = _searxng_cache.get()
    key = (base_url.rstrip("/"), query, language)
    while not _searxng_lock.acquire(blocking=False):
        await asyncio.sleep(0.025)
    try:
        if cache is not None and key in cache:
            return deepcopy(cache[key]) | {"cached": True}
        result = await _request_searxng(base_url, query, language)
        if cache is not None:
            cache[key] = deepcopy(result)
        return result
    finally:
        _searxng_lock.release()


async def _request_searxng(base_url: str, query: str, language: str | None) -> dict:
    global _searxng_next_request_at

    params = {"q": query, "format": "json", "categories": "general"}
    if language is not None:
        params["language"] = language
    try:
        request = httpx.Request(
            "GET", f"{base_url.rstrip('/')}{SEARXNG_SEARCH_ENDPOINT}?{urlencode(params)}",
            headers={"Accept": "application/json"},
        )
        if _searxng_next_request_at is not None:
            delay = _searxng_next_request_at - monotonic()
            if delay > 0:
                await sleep(delay)
        _searxng_next_request_at = monotonic() + SEARXNG_MIN_REQUEST_INTERVAL_SECONDS
        payload = await send_json(request, timeout=SEARXNG_TIMEOUT_SECONDS)
        hits = payload["results"]
        if not isinstance(hits, list):
            raise ValueError("Некоректний список результатів.")
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 403:
            return {"status": "error", "message": "SearXNG повернув HTTP 403. Перевірте доступ до JSON-пошуку."}
        return {"status": "error", "message": f"SearXNG відхилив пошук (HTTP {error.response.status_code})."}
    except (httpx.RequestError, OSError):
        return {"status": "error", "message": "Не вдалося з’єднатися з SearXNG. Перевірте контейнер і SEARXNG_URL."}
    except (KeyError, TypeError, ValueError):
        return {"status": "error", "message": "SearXNG повернув некоректну адресу або відповідь пошуку."}

    unresponsive_engines = payload.get("unresponsive_engines")
    if not hits and unresponsive_engines:
        return {
            "status": "error",
            "message": "SearXNG не отримав результатів від налаштованих пошуковиків.",
            "provider": "searxng",
            "query": query,
            "unresponsive_engines": unresponsive_engines,
        }
    result = _search_result(query, "searxng", hits)
    if unresponsive_engines:
        result["unresponsive_engines"] = unresponsive_engines
    return result


async def _openrouter_search(query: str) -> dict:
    api_key = os.environ.get(OPENROUTER_API_KEY_ENV, "").strip()
    if not api_key:
        return {
            "status": "error",
            "message": "Для вебпошуку потрібен OPENROUTER_API_KEY у середовищі процесу.",
        }

    body = {
        "model": OPENROUTER_SEARCH_MODEL,
        "messages": [
            {"role": "system", "content": WEB_SEARCH_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        "tools": [{
            "type": "openrouter:web_search",
            "parameters": {
                "engine": OPENROUTER_SEARCH_ENGINE,
                "max_results": MAX_SEARCH_SOURCES,
                "max_uses": OPENROUTER_SEARCH_MAX_USES,
                "max_characters": MAX_SOURCE_SNIPPET_LENGTH,
            },
        }],
        "max_tool_calls": OPENROUTER_SEARCH_MAX_TOOL_CALLS,
        "max_tokens": OPENROUTER_SEARCH_MAX_TOKENS,
    }
    request = httpx.Request(
        "POST", f"{OPENROUTER_BASE_URL.rstrip('/')}/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        payload = await send_json(request, timeout=OPENROUTER_SEARCH_TIMEOUT_SECONDS)
        message = payload["choices"][0]["message"]
        summary = message.get("content")
        citations = message.get("annotations") or []
        if not isinstance(citations, list):
            raise ValueError("Некоректний список джерел.")
    except httpx.HTTPStatusError as error:
        return {"status": "error", "message": f"OpenRouter відхилив вебпошук (HTTP {error.response.status_code})."}
    except (httpx.RequestError, OSError):
        return {"status": "error", "message": "Не вдалося отримати результати вебпошуку від OpenRouter."}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return {"status": "error", "message": "OpenRouter повернув некоректну відповідь вебпошуку."}

    hits = []
    for annotation in citations:
        if not isinstance(annotation, dict) or annotation.get("type") != "url_citation":
            continue
        hits.append(annotation.get("url_citation", annotation))
    return _search_result(query, "openrouter", hits, summary if isinstance(summary, str) else "")


def _search_result(query: str, provider: str, hits: list, summary: str = "") -> dict:
    sources = {}
    for hit in hits:
        if not isinstance(hit, dict) or not isinstance(url := hit.get("url"), str):
            continue
        url = url.strip()
        try:
            address = urlsplit(url)
        except ValueError:
            continue
        if address.scheme not in {"http", "https"} or not address.netloc:
            continue
        title = str(hit.get("title") or url)
        snippet = unescape(re.sub(r"<[^>]+>", "", str(hit.get("content") or "")))
        source = {"url": url, "title": title, "snippet": snippet[:MAX_SOURCE_SNIPPET_LENGTH]}
        if "coordinates" in hit:
            source["coordinates"] = hit["coordinates"]
        sources.setdefault(url, source)
        if len(sources) == MAX_SEARCH_SOURCES:
            break
    if not sources:
        return {"status": "no_results", "message": "Вебпошук не повернув джерел із посиланнями."}
    return {
        "status": "ok",
        "query": query,
        "provider": provider,
        "searched_on": datetime.now(UTC).date().isoformat(),
        "summary": summary.strip(),
        "results": list(sources.values()),
    }
