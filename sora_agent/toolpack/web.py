"""Web search and page-extraction tools."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Annotated, Any

from ..net import ssl_context, urlopen
from ..tools import Tool, ToolRegistry
from .safety import assert_public_peer, assert_public_url

_USER_AGENT = "SoraAgent/0.1 (+https://github.com/Mochi-Sora/SoraAgent)"


class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject private/loopback destinations before following a redirect."""

    def __init__(self, allow_private: bool) -> None:
        super().__init__()
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        assert_public_url(newurl, allow_private=self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> Any:
    body = None
    request_headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    if headers:
        request_headers.update(headers)
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=body, headers=request_headers, method="POST" if body else "GET"
    )
    with urlopen(request, timeout=timeout) as response:
        raw = response.read(2_000_000)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _search_results(payload: Any) -> list[dict[str, str]]:
    if not isinstance(payload, dict):
        return []
    candidates = payload.get("results")
    if not isinstance(candidates, list):
        web = payload.get("web")
        candidates = web.get("results") if isinstance(web, dict) else []
    out: list[dict[str, str]] = []
    for item in candidates if isinstance(candidates, list) else []:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "title": str(item.get("title") or item.get("name") or "").strip(),
                "url": str(item.get("url") or item.get("link") or "").strip(),
                "snippet": str(
                    item.get("content")
                    or item.get("description")
                    or item.get("snippet")
                    or ""
                ).strip(),
            }
        )
    return [item for item in out if item["url"]]


def _render_results(query: str, results: list[dict[str, str]]) -> str:
    if not results:
        return f"No web results for {query!r}."
    lines = [f"Web results for {query!r}:"]
    for index, item in enumerate(results, 1):
        lines.append("")
        lines.append("{}. {}".format(index, item["title"] or "(untitled)"))
        lines.append("   {}".format(item["url"]))
        if item["snippet"]:
            lines.append("   {}".format(item["snippet"][:500]))
    return "\n".join(lines)


class _HTMLText(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "svg"})
    _BLOCK = frozenset(
        {
            "p",
            "div",
            "section",
            "article",
            "header",
            "footer",
            "li",
            "tr",
            "br",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "pre",
            "blockquote",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP:
            self._skip_depth += 1
        elif lower == "title":
            self._in_title = True
        elif lower in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif lower == "title":
            self._in_title = False
        elif lower in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._skip_depth:
            return
        text = " ".join(str(data).split())
        if text:
            self.parts.append(text + " ")

    def text(self) -> str:
        value = "".join(self.parts)
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n\s*\n+", "\n\n", value)
        return value.strip()


_DDG_HTML_URL = "https://html.duckduckgo.com/html/"
_DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
_SEARCH_CACHE_TTL = 300.0
_SEARCH_CACHE_MAX = 128
_DDG_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_DDG_VOID = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


class _SearchConfigError(ValueError):
    """A provider is selected without the credentials or URL it needs."""


_search_cache: dict[tuple[str, str, int], tuple[float, list[dict[str, str]]]] = {}
_search_cache_lock = threading.Lock()


def _cache_key(provider: str, query: str, count: int) -> tuple[str, str, int]:
    return (provider, " ".join(query.lower().split()), count)


def _cache_get(key: tuple[str, str, int]) -> list[dict[str, str]] | None:
    now = time.monotonic()
    with _search_cache_lock:
        entry = _search_cache.get(key)
        if entry is None:
            return None
        expires, results = entry
        if expires <= now:
            _search_cache.pop(key, None)
            return None
        return results


def _cache_put(key: tuple[str, str, int], results: list[dict[str, str]]) -> None:
    if not results:
        return
    now = time.monotonic()
    with _search_cache_lock:
        _search_cache.pop(key, None)
        for stale in [
            name for name, (expires, _) in _search_cache.items() if expires <= now
        ]:
            _search_cache.pop(stale, None)
        while len(_search_cache) >= _SEARCH_CACHE_MAX:
            _search_cache.pop(next(iter(_search_cache)), None)
        _search_cache[key] = (now + _SEARCH_CACHE_TTL, results)


def _clear_search_cache() -> None:
    with _search_cache_lock:
        _search_cache.clear()


def _decode_ddg_href(href: str) -> str:
    value = str(href or "").strip()
    if not value:
        return ""
    if value.startswith("//"):
        value = "https:" + value
    parsed = urllib.parse.urlsplit(value)
    if parsed.path.startswith("/l/") and (
        not parsed.netloc or parsed.netloc.lower().endswith("duckduckgo.com")
    ):
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return target
    return value


class _DuckDuckGoParser(HTMLParser):
    """Extract ``result__a`` links and ``result__snippet`` text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._active: dict[str, str] | None = None
        self._mode: str | None = None
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            url = _decode_ddg_href(values.get("href") or "")
            if url and "duckduckgo.com/y.js" not in url:
                self._active = {"title": "", "url": url, "snippet": ""}
                self.results.append(self._active)
                self._mode = "title"
                self._depth = 1
            else:
                self._active = None
                self._mode = None
            return
        if (
            self._active is not None
            and self._mode is None
            and "result__snippet" in classes
        ):
            self._mode = "snippet"
            self._depth = 1
            return
        if self._mode is not None and tag not in _DDG_VOID:
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._mode is None or tag in _DDG_VOID:
            return
        self._depth -= 1
        if self._depth <= 0:
            self._mode = None
            self._depth = 0

    def handle_data(self, data: str) -> None:
        if self._active is None or self._mode is None:
            return
        if self._mode == "title":
            self._active["title"] += data
        else:
            self._active["snippet"] += data


class _DuckDuckGoLiteParser(HTMLParser):
    """Extract ``result-link`` links and ``result-snippet`` text from lite."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._active: dict[str, str] | None = None
        self._mode: str | None = None
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if tag == "a" and "result-link" in classes:
            url = _decode_ddg_href(values.get("href") or "")
            if url and "duckduckgo.com/y.js" not in url:
                self._active = {"title": "", "url": url, "snippet": ""}
                self.results.append(self._active)
                self._mode = "title"
                self._depth = 1
            else:
                self._active = None
                self._mode = None
            return
        if (
            self._active is not None
            and self._mode is None
            and "result-snippet" in classes
        ):
            self._mode = "snippet"
            self._depth = 1
            return
        if self._mode is not None and tag not in _DDG_VOID:
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._mode is None or tag in _DDG_VOID:
            return
        self._depth -= 1
        if self._depth <= 0:
            self._mode = None
            self._depth = 0

    def handle_data(self, data: str) -> None:
        if self._active is None or self._mode is None:
            return
        if self._mode == "title":
            self._active["title"] += data
        else:
            self._active["snippet"] += data


def _normalize_ddg_results(
    results: list[dict[str, str]], limit: int
) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for item in results:
        title = " ".join(item["title"].split())
        snippet = " ".join(item["snippet"].split())
        if title and item["url"]:
            normalized.append(
                {"title": title, "url": item["url"], "snippet": snippet}
            )
    return normalized[:limit]


def _parse_ddg_results(html: str, limit: int) -> list[dict[str, str]]:
    parser = _DuckDuckGoParser()
    parser.feed(html)
    return _normalize_ddg_results(parser.results, limit)


def _parse_ddg_lite_results(html: str, limit: int) -> list[dict[str, str]]:
    parser = _DuckDuckGoLiteParser()
    parser.feed(html)
    return _normalize_ddg_results(parser.results, limit)


def _ddg_get(url: str, timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": _DDG_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.8",
            "Referer": "https://duckduckgo.com/",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", 200)
        raw = response.read(2_000_000)
        charset = response.headers.get_content_charset() or "utf-8"
    return status, raw.decode(charset, errors="replace")


def _duckduckgo_html_search(
    query: str, limit: int, timeout: float
) -> list[dict[str, str]]:
    url = _DDG_HTML_URL + "?" + urllib.parse.urlencode(
        {"q": query, "kl": "wt-wt"}
    )
    status, text = _ddg_get(url, timeout)
    if status != 200:
        raise ValueError(
            f"DuckDuckGo returned HTTP {status} (challenge or rate limit)"
        )
    results = _parse_ddg_results(text, limit)
    if not results and ("anomaly" in text.lower() or "challenge" in text.lower()):
        raise ValueError("DuckDuckGo returned a bot challenge")
    return results


def _duckduckgo_lite_search(
    query: str, limit: int, timeout: float
) -> list[dict[str, str]]:
    url = _DDG_LITE_URL + "?" + urllib.parse.urlencode(
        {"q": query, "kl": "wt-wt"}
    )
    status, text = _ddg_get(url, timeout)
    if status != 200:
        raise ValueError(
            f"DuckDuckGo lite returned HTTP {status} (challenge or rate limit)"
        )
    results = _parse_ddg_lite_results(text, limit)
    if not results and ("anomaly" in text.lower() or "challenge" in text.lower()):
        raise ValueError("DuckDuckGo lite returned a bot challenge")
    return results


def _duckduckgo_search(query: str, limit: int, timeout: float) -> list[dict[str, str]]:
    try:
        return _duckduckgo_html_search(query, limit, timeout)
    except (urllib.error.URLError, TimeoutError, OSError):
        raise
    except ValueError as html_exc:
        try:
            results = _duckduckgo_lite_search(query, limit, timeout)
        except (ValueError, urllib.error.URLError, TimeoutError, OSError) as lite_exc:
            raise ValueError(f"{html_exc}; lite fallback: {lite_exc}") from lite_exc
        if results:
            return results
        raise ValueError(str(html_exc)) from html_exc


def _searxng_search(
    query: str, limit: int, timeout: float, base_url: str
) -> list[dict[str, str]]:
    base = base_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError("SearXNG URL must start with http:// or https://")
    endpoint = base if base.endswith("/search") else base + "/search"
    url = endpoint + "?" + urllib.parse.urlencode(
        {"q": query, "format": "json"}
    )
    try:
        payload = _http_json(url, timeout=timeout)
    except ValueError as exc:
        raise ValueError(
            f"{exc}; make sure the SearXNG instance allows the json format "
            "(settings.yml formats includes json)"
        ) from exc
    return _search_results(payload)[:limit]


def _search_with_provider(
    search: Any, provider: str, query: str, count: int, timeout: float
) -> list[dict[str, str]]:
    if provider == "duckduckgo":
        return _duckduckgo_search(query, count, timeout)
    if provider == "searxng":
        base = search.effective_searxng_url()
        if not base:
            raise _SearchConfigError(
                "web_search provider 'searxng' is selected but no SearXNG URL is "
                "set (SORA_SEARXNG_URL / features.web_search.searxng_url)."
            )
        return _searxng_search(query, count, timeout, base)
    if provider == "tavily":
        if not search.tavily_api_key:
            raise _SearchConfigError(
                "web_search provider 'tavily' is selected but TAVILY_API_KEY is "
                "not set (environment or secrets.env)."
            )
        payload = _http_json(
            "https://api.tavily.com/search",
            payload={
                "api_key": search.tavily_api_key,
                "query": query,
                "max_results": count,
                "include_answer": False,
            },
            timeout=timeout,
        )
        return _search_results(payload)
    if provider == "brave":
        if not search.brave_api_key:
            raise _SearchConfigError(
                "web_search provider 'brave' is selected but "
                "BRAVE_SEARCH_API_KEY is not set (environment or secrets.env)."
            )
        url = (
            "https://api.search.brave.com/res/v1/web/search?"
            + urllib.parse.urlencode({"q": query, "count": count})
        )
        payload = _http_json(
            url,
            headers={
                "X-Subscription-Token": search.brave_api_key,
                "Accept": "application/json",
            },
            timeout=timeout,
        )
        return _search_results(payload)
    if provider == "custom":
        if not search.url:
            raise _SearchConfigError(
                "web_search provider 'custom' is selected but no "
                "SORA_WEB_SEARCH_URL / features.web_search.url is set."
            )
        headers = {}
        if search.api_key:
            headers["Authorization"] = "Bearer " + search.api_key
        payload = _http_json(
            search.url,
            payload={"query": query, "limit": count},
            headers=headers,
            timeout=timeout,
        )
        return _search_results(payload)
    raise _SearchConfigError(f"unknown web_search provider: {provider!r}")


def _fallback_providers(search: Any, provider: str) -> list[str]:
    """Ordered fallbacks for the keyless default that is often challenged."""

    if provider != "duckduckgo":
        return []
    fallbacks: list[str] = []
    if str(search.url).strip():
        fallbacks.append("custom")
    if str(search.tavily_api_key).strip():
        fallbacks.append("tavily")
    if str(search.brave_api_key).strip():
        fallbacks.append("brave")
    if search.effective_searxng_url():
        fallbacks.append("searxng")
    return fallbacks


def _extract_page(
    url: str,
    limit: int,
    allow_private: bool,
    timeout: float,
) -> str:
    """Extract one page in a child process so DNS/TLS can be killed."""
    try:
        target = assert_public_url(url, allow_private=allow_private)
    except ValueError as exc:
        return f"error: {exc}"
    request = urllib.request.Request(
        target,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
        },
    )
    try:
        opener = urllib.request.build_opener(
            _PublicRedirectHandler(allow_private),
            urllib.request.HTTPSHandler(context=ssl_context()),
        )
        with opener.open(request, timeout=timeout) as response:
            final_url = response.geturl()
            assert_public_url(final_url, allow_private=allow_private)
            if not allow_private:
                assert_public_peer(response, final_url)
            raw = response.read(max(4_000, limit * 4))
            charset = response.headers.get_content_charset() or "utf-8"
            content_type = response.headers.get("Content-Type", "")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return f"error: could not fetch {target}: {exc}"
    text = raw.decode(charset, errors="replace")
    if "html" in content_type.lower() or re.search(
        r"<html|<body|<p[\s>]", text[:2000], re.IGNORECASE
    ):
        parser = _HTMLText()
        parser.feed(text)
        title = parser.title.strip()
        body = parser.text()
    else:
        title = ""
        body = text
    body = body[: max(0, limit - 80)].rstrip()
    if len(body) >= limit - 80:
        body += "\n...[truncated]"
    lines = [f"URL: {final_url}"]
    if title:
        lines.append(f"Title: {title}")
    lines.append("")
    lines.append(body or "(no readable text)")
    return "\n".join(lines)


def register_web_tools(registry: ToolRegistry, config: Any) -> list[Tool]:
    added: list[Tool] = []

    def web_search(
        query: Annotated[str, "Search query"],
        limit: Annotated[int, "Maximum results (1-10)"] = 5,
    ) -> str:
        count = max(1, min(int(limit), 10, config.search_results))
        timeout = config.web_timeout
        search = config.web_search
        provider = search.resolved_provider()
        if provider == "off":
            return (
                "error: web_search is disabled by configuration "
                "(features.web_search.provider = 'off')."
            )
        cache_key = _cache_key(provider, query, count)
        cached = _cache_get(cache_key)
        if cached is not None:
            return _render_results(query, cached[:count])
        try:
            results = _search_with_provider(search, provider, query, count, timeout)
        except _SearchConfigError as exc:
            return f"error: {exc}"
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            failures = [str(exc)]
            for fallback in _fallback_providers(search, provider):
                try:
                    results = _search_with_provider(
                        search, fallback, query, count, timeout
                    )
                except (
                    _SearchConfigError,
                    urllib.error.URLError,
                    TimeoutError,
                    ValueError,
                    OSError,
                ) as fallback_exc:
                    failures.append(f"{fallback}: {fallback_exc}")
                    continue
                _cache_put(cache_key, results)
                note = (
                    f"Note: search provider {provider!r} failed ({exc}); "
                    f"results are from {fallback!r}."
                )
                return _render_results(query, results[:count]) + "\n\n" + note
            if provider == "duckduckgo":
                return (
                    "error: DuckDuckGo search failed: "
                    + "; ".join(failures)
                    + ". Keyless DuckDuckGo is frequently challenged from "
                    "servers. Set features.web_search.provider to searxng, "
                    "tavily, or brave (or a custom endpoint URL) for reliable "
                    "search."
                )
            return f"error: web search ({provider}) failed: {exc}"
        _cache_put(cache_key, results)
        return _render_results(query, results[:count])

    def web_extract(
        url: Annotated[str, "HTTP(S) page URL"],
        max_chars: Annotated[int, "Maximum characters to return"] = 15000,
    ) -> str:
        try:
            assert_public_url(
                url, allow_private=config.allow_private_network
            )
        except ValueError as exc:
            return f"error: {exc}"
        limit = max(500, min(int(max_chars), config.web_max_chars))
        from ..isolation import IsolationError, ToolTimeout, run_isolated

        try:
            return run_isolated(
                _extract_page,
                {
                    "url": str(url),
                    "limit": limit,
                    "allow_private": bool(config.allow_private_network),
                    "timeout": float(config.web_timeout),
                },
                timeout=float(config.web_timeout) + 3.0,
            )
        except ToolTimeout:
            return f"error: web extraction exceeded {config.web_timeout:g}s"
        except IsolationError as exc:
            return f"error: web extraction failed: {exc}"

    definitions = [
        Tool(
            web_search,
            "web_search",
            "Search the web for current information. Requires a configured search backend.",
            read_only=True,
            aliases=("search web", "internet search", "google", "tavily", "brave"),
        ),
        Tool(
            web_extract,
            "web_extract",
            "Fetch a public HTTP(S) page and return readable text. Use instead of raw curl.",
            read_only=True,
            aliases=("extract url", "read webpage", "fetch url", "browse page"),
        ),
    ]
    for definition in definitions:
        if not registry.has(definition.name):
            registry.add(definition)
            added.append(definition)
    return added
