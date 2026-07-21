"""PubMed retrieval cache, keyed by content.

Just a compute cache in front of NCBI, no user or conversation identity, so it
doesn't sneak state back into the agent. Two layers:

- abstracts (pmid -> Evidence). Abstracts don't change, so these never expire.
  This is the big win: the reflect loop re-fetches the same PMIDs and repeat
  questions overlap.
- searches (query key -> PMID list). Results drift as papers get indexed, so
  these carry a timestamp and expire after search_ttl (5 days), which forces a
  fresh search now and then.

Saved as one JSON file (atomic write) so it lasts across runs. It lives inside
PubMedClient, nodes never touch it. Thread-safe. A client with no cache just
hits NCBI, so tests aren't affected.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

from agent.logging_config import get_logger
from agent.state import Evidence

log = get_logger("agent.cache")

DEFAULT_CACHE_PATH = ".cache/pubmed.json"
DEFAULT_SEARCH_TTL = 5 * 24 * 60 * 60  # 5 days in seconds
_SCHEMA_VERSION = 1


def make_search_key(
    query: str,
    mindate: str | int | None,
    maxdate: str | int | None,
    article_types: list[str] | None,
    retmax: int,
) -> str:
    """Stable key for a search.

    Normalizes so equal searches collide: whitespace-collapsed lowercase query
    (PubMed is case-insensitive), sorted lowercase types, dates as strings.
    Returned as compact JSON so it's readable in the cache file.
    """
    canonical = {
        "q": " ".join(query.strip().lower().split()),
        "mindate": str(mindate) if mindate is not None else None,
        "maxdate": str(maxdate) if maxdate is not None else None,
        "types": sorted(t.strip().lower() for t in (article_types or [])),
        "retmax": int(retmax),
    }
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"))


class RetrievalCache:
    """Thread-safe JSON-file cache for PubMed searches and abstracts."""

    def __init__(
        self,
        path: str | os.PathLike = DEFAULT_CACHE_PATH,
        *,
        search_ttl: float = DEFAULT_SEARCH_TTL,
        now=time.time,
    ) -> None:
        self._path = Path(path)
        self._search_ttl = search_ttl
        self._now = now  # swappable for tests
        self._lock = threading.Lock()
        self._abstracts: dict[str, Evidence] = {}
        self._searches: dict[str, dict] = {}  # key -> {"pmids": [...], "ts": float}
        self._dirty = False
        self._load()

    # persistence

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if data.get("version") != _SCHEMA_VERSION:
                log.warning("cache: schema mismatch, ignoring %s", self._path)
                return
            self._abstracts = data.get("abstracts", {})
            self._searches = data.get("searches", {})
            log.debug(
                "cache: loaded %d abstracts, %d searches from %s",
                len(self._abstracts),
                len(self._searches),
                self._path,
            )
        except (OSError, ValueError) as exc:
            # a corrupt cache isn't fatal, just start empty
            log.warning("cache: could not read %s (%s); starting empty", self._path, exc)

    def flush(self) -> None:
        """Write to disk if dirty. Atomic: temp file then rename."""
        with self._lock:
            if not self._dirty:
                return
            self._purge_expired_searches()
            payload = {
                "version": _SCHEMA_VERSION,
                "abstracts": self._abstracts,
                "searches": self._searches,
            }
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                os.replace(tmp, self._path)  # atomic on posix
            except OSError as exc:
                log.warning("cache: failed to write %s (%s)", self._path, exc)
                if os.path.exists(tmp):
                    os.unlink(tmp)
                return
            self._dirty = False

    def _purge_expired_searches(self) -> None:
        cutoff = self._now() - self._search_ttl
        expired = [k for k, v in self._searches.items() if v.get("ts", 0) < cutoff]
        for k in expired:
            del self._searches[k]

    # search layer

    def get_search(self, key: str) -> list[str] | None:
        """Cached PMIDs for a search key, or None if missing or expired."""
        with self._lock:
            entry = self._searches.get(key)
            if entry is None:
                return None
            if self._now() - entry.get("ts", 0) >= self._search_ttl:
                return None  # stale, treat as a miss
            return list(entry["pmids"])

    def put_search(self, key: str, pmids: list[str]) -> None:
        with self._lock:
            self._searches[key] = {"pmids": list(pmids), "ts": self._now()}
            self._dirty = True

    # abstract layer

    def get_abstracts(
        self, pmids: list[str]
    ) -> tuple[dict[str, Evidence], list[str]]:
        """Split pmids into cached hits ({pmid: Evidence}) and misses (list).

        Misses keep input order and are deduped. Hits are copies so a caller
        like grade can't mutate what's in the cache.
        """
        with self._lock:
            hits: dict[str, Evidence] = {}
            misses: list[str] = []
            for p in pmids:
                ev = self._abstracts.get(p)
                if ev is not None:
                    hits[p] = dict(ev)  # copy, don't hand out the cached object
                elif p not in misses:
                    misses.append(p)
            return hits, misses

    def put_abstracts(self, records: list[Evidence]) -> None:
        with self._lock:
            for ev in records:
                self._abstracts[ev["pmid"]] = dict(ev)
            if records:
                self._dirty = True

    # introspection for tests / diagnostics

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"abstracts": len(self._abstracts), "searches": len(self._searches)}
