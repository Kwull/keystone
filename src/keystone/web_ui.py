"""Operational status dashboard and JSON API for monitoring Keystone.

The dashboard itself is a React + shadcn/ui single-page app (source in ``web/``)
compiled to one self-contained HTML file, ``keystone/ui/index.html``. This module
serves that file with the current status embedded as a JSON seed, so the page
paints instantly and then refreshes itself from the JSON endpoints below.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from functools import lru_cache
from html.parser import HTMLParser
from importlib import resources
from ipaddress import ip_address
from typing import Any

from aiohttp import web
from aiohttp.typedefs import Handler

from .auth import normalize_ip
from .brand import APP_NAME
from .history import HistoryStore
from .history_query import HistoryQuery, query_history
from .peer_networks import parse_peer_network

LOG = logging.getLogger(__name__)

# No outside party can register these names in public DNS, so none of them can be pointed
# at a private address for a DNS-rebinding attack.
_PRIVATE_HOST_SUFFIXES = (
    ".localhost", ".local", ".lan", ".home", ".internal", ".localdomain", ".home.arpa",
)
_HOST_REJECTION_LOG_INTERVAL_S = 60.0

_SAFE_THUMB_RE = re.compile(r"^data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$")
_MAX_RENDER_THUMB_CHARS = 20_000
_MAX_SEED_ITEMS = 60

_SEED_PLACEHOLDER = "<!--keystone:initial-data-->"


_SCRIPT_TYPE_KEYWORDS = frozenset({"", "module", "importmap", "speculationrules"})
_JS_MIME_TYPES = frozenset(
    {
        "application/ecmascript",
        "application/javascript",
        "application/x-ecmascript",
        "application/x-javascript",
        "text/ecmascript",
        "text/javascript",
        "text/javascript1.0",
        "text/javascript1.1",
        "text/javascript1.2",
        "text/javascript1.3",
        "text/javascript1.4",
        "text/javascript1.5",
        "text/jscript",
        "text/livescript",
        "text/x-ecmascript",
        "text/x-javascript",
    }
)


class _InlineScriptExtractor(HTMLParser):
    """Extract executable inline ``<script>`` bodies using an HTML parser (not regex)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.bodies: list[str] = []
        self._chunks: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        # HTML5 first-attribute-wins semantics when an attribute name is repeated.
        attr_map: dict[str, str] = {}
        for k, v in attrs:
            attr_map.setdefault(k.lower(), (v or "").strip().lower())
        if "src" in attr_map:
            return
        raw_type = attr_map.get("type", "")
        media_type = raw_type.split(";", 1)[0].strip()
        if raw_type not in _SCRIPT_TYPE_KEYWORDS and media_type not in _JS_MIME_TYPES:
            return
        self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._chunks is not None:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._chunks is not None and tag.lower() == "script":
            body = "".join(self._chunks)
            if body:
                self.bodies.append(body)
            self._chunks = None


def _extract_inline_scripts(document: str) -> list[str]:
    parser = _InlineScriptExtractor()
    parser.feed(document)
    parser.close()
    return parser.bodies


def _host_name(host_header: str) -> str:
    """Return the lowercased name or address of a ``Host`` header, without its port."""
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1:].partition("]")[0]
    if host.count(":") == 1:
        host = host.partition(":")[0]
    return host.rstrip(".")


def _host_is_served(host_header: str, allowed_hosts: frozenset[str]) -> bool:
    """Whether the dashboard answers a request addressed to this ``Host``.

    A browser sends the name it resolved, so a page on a public name that re-resolves to the
    dashboard's address (DNS rebinding) is recognizable by that name. IP literals and names
    that only resolve inside a private network cannot be used that way.
    """
    if "*" in allowed_hosts:
        return True
    name = _host_name(host_header)
    return (
        not name
        or normalize_ip(name) is not None
        or "." not in name
        or name.endswith(_PRIVATE_HOST_SUFFIXES)
        or name in allowed_hosts
    )


def _safe_thumb_uri(raw: Any) -> str | None:
    if not isinstance(raw, str) or len(raw) > _MAX_RENDER_THUMB_CHARS:
        return None
    if _SAFE_THUMB_RE.match(raw):
        return raw
    return None


def _safe_json_for_script(data: Any) -> str:
    """JSON that cannot terminate the surrounding <script> element or open a comment."""
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _clean_items(items: Any) -> list[dict[str, Any]]:
    """Bound the seed size and drop any thumbnail that isn't a small raster data URI."""
    cleaned: list[dict[str, Any]] = []
    if not isinstance(items, list):
        return cleaned
    for raw in items[:_MAX_SEED_ITEMS]:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        if "thumbnail" in item:
            safe = _safe_thumb_uri(item.get("thumbnail"))
            if safe:
                item["thumbnail"] = safe
            else:
                item.pop("thumbnail", None)
        cleaned.append(item)
    return cleaned


_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
</head>
<body style="font:14px/1.5 system-ui,sans-serif;max-width:40rem;margin:4rem auto;padding:0 1rem">
<h1 style="font-size:20px">{title}</h1>
<p>The dashboard bundle (<code>keystone/ui/index.html</code>) is missing from this install.
Build it with <code>cd web &amp;&amp; npm ci &amp;&amp; npm run build</code>.</p>
<p>The JSON API still works: <a href="api/status">/api/status</a>, <a href="api/events">/api/events</a>,
<a href="api/activity">/api/activity</a>.</p>
{seed}
</body>
</html>
"""


@lru_cache(maxsize=1)
def _load_template() -> str | None:
    try:
        return resources.files("keystone").joinpath("ui", "index.html").read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return None


@lru_cache(maxsize=1)
def _content_security_policy() -> str:
    """CSP that allows exactly the bundle's inline scripts (by hash) and nothing remote."""
    template = _load_template() or ""
    hashes = [
        f"'sha256-{base64.b64encode(hashlib.sha256(body.encode('utf-8')).digest()).decode('ascii')}'"
        for body in _extract_inline_scripts(template)
    ]
    script_src = " ".join(hashes) if hashes else "'none'"
    return (
        "default-src 'none'; "
        f"script-src {script_src}; "
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src data:; "
        "connect-src 'self'; "
        # Home Assistant Ingress frames the page from the same origin.
        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
    )


def _render_dashboard(
    status: dict[str, Any],
    events: list[dict[str, Any]],
    activity: list[dict[str, Any]] | None = None,
    *,
    generated_at_ms: int | None = None,
    demo: dict[str, Any] | None = None,
) -> str:
    """Return the dashboard HTML with the current state embedded as a JSON seed.

    The same document works when served (it then polls ``/api/*`` every few
    seconds) and when saved to disk, where it renders as a static snapshot.
    ``demo`` (``{"link": url | None, "queue": [events]}``) marks sample data:
    the page then never polls, animates its counters, and releases the queued
    events one at a time.
    """
    status = status if isinstance(status, dict) else {}
    payload = {
        "generatedAt": int(generated_at_ms if generated_at_ms is not None else time.time() * 1000),
        "status": status,
        "events": _clean_items(events),
        "activity": _clean_items(activity if activity is not None else []),
    }
    if demo is not None:
        link = demo.get("link")
        payload["demo"] = {
            "link": link if isinstance(link, str) and link.startswith(("https://", "http://", "/")) else None,
            "queue": _clean_items(demo.get("queue") or []),
        }
    seed = (
        '<script id="keystone-initial-data" type="application/json">'
        f"{_safe_json_for_script(payload)}</script>"
    )

    template = _load_template()
    if template is None:
        title = html.escape(str(status.get("app") or APP_NAME))
        return _FALLBACK_HTML.format(title=title, seed=seed)
    if _SEED_PLACEHOLDER in template:
        return template.replace(_SEED_PLACEHOLDER, seed, 1)
    return template.replace("</body>", f"{seed}</body>", 1)


def create_status_app(
    status_provider: Callable[[], dict[str, Any]],
    events_provider: Callable[[], list[dict[str, Any]]] | None = None,
    activity_provider: Callable[[], list[dict[str, Any]]] | None = None,
    *,
    history: HistoryStore | None = None,
    allowed_clients: Iterable[str] = (),
    allowed_hosts: Iterable[str] = (),
) -> web.Application:
    networks = [parse_peer_network(entry) for entry in allowed_clients]
    served_hosts = frozenset(allowed_hosts)
    last_host_rejection = float("-inf")

    @web.middleware
    async def only_served_hosts(request: web.Request, handler: Handler) -> web.StreamResponse:
        nonlocal last_host_rejection
        # The raw header: request.host substitutes this machine's FQDN when a client omits it.
        host = request.headers.get("Host", "")
        if request.path != "/healthz" and not _host_is_served(host, served_hosts):
            now = time.monotonic()
            if now - last_host_rejection >= _HOST_REJECTION_LOG_INTERVAL_S:
                last_host_rejection = now
                LOG.warning(
                    "Rejected dashboard request for host %r from %s; add the name to "
                    "web.allowed_hosts if this is your reverse proxy",
                    host[:255],
                    request.remote,
                )
            raise web.HTTPForbidden(
                text="This host name is not served by the dashboard. Open it by IP address, "
                "or add the name to web.allowed_hosts (KEYSTONE_WEB_ALLOWED_HOSTS)."
            )
        return await handler(request)

    @web.middleware
    async def only_allowed_clients(request: web.Request, handler: Handler) -> web.StreamResponse:
        remote = normalize_ip(request.remote)
        allowed = remote is not None and any(ip_address(remote) in network for network in networks)
        # Liveness probes, such as the Linux installer's, may come from outside the list.
        if not allowed and request.path != "/healthz":
            raise web.HTTPForbidden(text="This client is not allowed to open the dashboard")
        return await handler(request)

    app = web.Application(
        middlewares=[*([only_allowed_clients] if networks else []), only_served_hosts]
    )

    if history is None and events_provider is None:
        raise ValueError("A history store or events provider is required")

    def _uses_live_history() -> bool:
        if history is None or history.pending_writes:
            return True
        dropped = history.dropped_activity_times
        if not dropped:
            return False
        # Rejected records stay visible for as long as their live buffers retain them.
        return any(
            item.get("timestamp") in dropped
            for provider in (events_provider, activity_provider) if provider
            for item in provider()
        )

    async def _get_recent(
        archived: Callable[[], list[dict[str, Any]]] | None,
        live: Callable[[], list[dict[str, Any]]] | None,
    ) -> list[dict[str, Any]]:
        if archived and not _uses_live_history():
            try:
                return await asyncio.to_thread(archived)
            except (sqlite3.Error, OSError):
                pass
        if live:
            return live()
        raise web.HTTPServiceUnavailable(text="Activity history is unavailable")

    async def _get_events() -> list[dict[str, Any]]:
        return await _get_recent(history.latest_events if history else None, events_provider)

    async def _get_activity() -> list[dict[str, Any]]:
        return await _get_recent(
            history.latest_activity if history else None, activity_provider or events_provider
        )

    async def index(_request: web.Request) -> web.Response:
        events = await _get_events()
        activity = await _get_activity() if history is not None or activity_provider else None
        resp = web.Response(
            text=_render_dashboard(status_provider(), events, activity),
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": _content_security_policy(),
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )
        resp.enable_compression()
        return resp

    async def api_status(_request: web.Request) -> web.Response:
        return web.json_response(status_provider())

    async def api_events(_request: web.Request) -> web.Response:
        return web.json_response({"events": await _get_events()})

    async def api_activity(_request: web.Request) -> web.Response:
        return web.json_response({"activity": await _get_activity()})

    async def api_history(request: web.Request) -> web.Response:
        assert history is not None
        try:
            query = HistoryQuery.parse(request.query)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if history.pending_writes:
            await asyncio.to_thread(history.retry_pending)
        if _uses_live_history():
            raise web.HTTPServiceUnavailable(text="Activity history is incomplete; showing live activity")
        try:
            result = await asyncio.to_thread(query_history, history, query)
        except (sqlite3.Error, OSError) as exc:
            raise web.HTTPServiceUnavailable(text="Activity history is unavailable") from exc
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def healthz(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    app.router.add_get("/", index)
    app.router.add_get("/api/status", api_status)
    app.router.add_get("/api/events", api_events)
    app.router.add_get("/api/activity", api_activity)
    if history is not None:
        app.router.add_get("/api/history", api_history)
    app.router.add_get("/healthz", healthz)
    return app
