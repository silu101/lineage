"""Local cache so each source is fetched once.

One JSON file per source, keyed by a hash of its normalised URL, holding the
extracted document and when it was fetched. Failures are cached too (with
their reason) so a dead link is not retried on every run; ``refresh``
ignores the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

DEFAULT_DIR = Path(os.environ.get("LINEAGE_CACHE_DIR", Path.home() / ".cache" / "lineage"))

_TRACKING = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src")


def normalise_url(url: str) -> str:
    """Lower-case scheme and host, drop fragments, tracking parameters and a trailing slash."""
    p = urlsplit(url.strip())
    query = "&".join(
        q for q in p.query.split("&") if q and not any(q.split("=")[0].lower().startswith(t) for t in _TRACKING)
    )
    path = p.path.rstrip("/") or "/"
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), path, query, ""))


def url_key(url: str) -> str:
    return hashlib.sha256(normalise_url(url).encode()).hexdigest()[:20]


class Cache:
    def __init__(self, root: Optional[Path | str] = None, refresh: bool = False):
        self.root = Path(root) if root else DEFAULT_DIR
        self.refresh = refresh
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Optional[dict]:
        if self.refresh:
            self.misses += 1
            return None
        p = self._path(key)
        if not p.exists():
            self.misses += 1
            return None
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            self.misses += 1
            return None
        self.hits += 1
        return data

    def put(self, key: str, data: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {**data, "cached_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False))
        tmp.replace(p)
