"""A small, polite HTTP client built on urllib.

The actual network call is a plain function (``fetch``) so tests can swap in
a fake that serves saved responses. The client adds what every caller needs:
robots.txt checks for web pages, a minimum gap between requests to the same
host, one retry on rate limiting, and a size cap.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import urlsplit

USER_AGENT = "lineage/0.1 (claim provenance tracer)"
MAX_BYTES = 25 * 1024 * 1024
MAX_DELAY = 30.0
# Documented request gaps for APIs, which have no robots.txt Crawl-delay.
HOST_DELAYS = {"export.arxiv.org": 3.0}


class FetchError(Exception):
    """A source could not be fetched. ``reason`` is short and human-readable."""

    def __init__(self, url: str, reason: str):
        super().__init__(f"{url}: {reason}")
        self.url = url
        self.reason = reason


@dataclass
class Response:
    url: str  # final URL after redirects
    status: int
    body: bytes
    content_type: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        charset = "utf-8"
        if "charset=" in self.content_type:
            charset = self.content_type.split("charset=")[-1].split(";")[0].strip() or charset
        try:
            return self.body.decode(charset, errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")


Fetch = Callable[[str, dict[str, str]], Response]


def urllib_fetch(url: str, headers: dict[str, str], timeout: float = 20.0) -> Response:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(MAX_BYTES + 1)
            return Response(r.geturl(), r.status, body, r.headers.get("Content-Type", ""), dict(r.headers))
    except urllib.error.HTTPError as e:
        return Response(url, e.code, e.read()[:MAX_BYTES] if e.fp else b"", e.headers.get("Content-Type", ""),
                        dict(e.headers or {}))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise FetchError(url, f"network error: {getattr(e, 'reason', e)}") from e


class HttpClient:
    def __init__(
        self,
        fetch: Fetch = urllib_fetch,
        respect_robots: bool = True,
        min_interval: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._fetch = fetch
        self.respect_robots = respect_robots
        self.min_interval = min_interval
        self._sleep, self._clock = sleep, clock
        self._last: dict[str, float] = {}
        self._robots: dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._delay: dict[str, float] = dict(HOST_DELAYS)  # host -> seconds between requests
        self.requests = 0  # network requests made, for cost reporting

    def get(self, url: str, headers: Optional[dict[str, str]] = None, api: bool = False) -> Response:
        """GET ``url``. ``api=True`` skips robots.txt (for documented public APIs)."""
        scheme = urlsplit(url).scheme
        if scheme not in ("http", "https"):
            raise FetchError(url, f"unsupported scheme: {scheme or 'none'}")
        if self.respect_robots and not api and not self._allowed(url):
            raise FetchError(url, "disallowed by robots.txt")
        hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
        resp = self._send(url, hdrs)
        if resp.status in (429, 503):
            wait = _retry_after(resp.headers.get("Retry-After"), default=3.0)
            self._sleep(min(wait, 10.0))
            resp = self._send(url, hdrs)
        if resp.status == 404:
            raise FetchError(url, "not found (404)")
        if resp.status in (401, 402, 403):
            raise FetchError(url, f"access denied ({resp.status}), probably paywalled or blocked")
        if resp.status >= 400:
            raise FetchError(url, f"HTTP {resp.status}")
        if len(resp.body) > MAX_BYTES:
            raise FetchError(url, "response too large")
        return resp

    def _send(self, url: str, headers: dict[str, str]) -> Response:
        host = urlsplit(url).netloc.lower()
        last = self._last.get(host)
        if last is not None:
            wait = max(self.min_interval, self._delay.get(host, 0.0)) - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self.requests += 1
        try:
            return self._fetch(url, headers)
        finally:
            self._last[host] = self._clock()

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self._send(root + "/robots.txt", {"User-Agent": USER_AGENT})
                if r.status >= 400:
                    rp = None  # no robots.txt: everything allowed
                else:
                    rp.parse(r.text().splitlines())
                    if delay := rp.crawl_delay(USER_AGENT):  # e.g. arxiv.org asks for 15 s
                        self._delay[parts.netloc.lower()] = min(float(delay), MAX_DELAY)
            except FetchError:
                rp = None
            self._robots[root] = rp
        rp = self._robots[root]
        return rp is None or rp.can_fetch(USER_AGENT, url)


def _retry_after(value: Optional[str], default: float) -> float:
    try:
        return float(value) if value else default
    except ValueError:
        return default
