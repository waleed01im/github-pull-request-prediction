import logging
import os
import time

import httpx
from dotenv import load_dotenv
from postgrest.exceptions import APIError
from supabase import create_client

load_dotenv()
log = logging.getLogger("app.db")

CACHE_TTL_SECONDS = 3600      # 1 ghanta
MAX_ATTEMPTS = 3
RETRY_STATUSES = {429, 500, 502, 503, 504}


class DataSourceError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


_client = None


def get_client():
    global _client
    if _client is None:
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_ANON_KEY")
        if not url or not key:
            log.error("SUPABASE_URL or SUPABASE_ANON_KEY missing in .env")
            raise DataSourceError(500, "Server is misconfigured.")
        _client = create_client(url, key)
    return _client


# errors + retries 
def _status_of(exc):
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return 503
    code = str(getattr(exc, "code", ""))
    if code.isdigit():
        return int(code)
    if code in ("PGRST205", "42P01"):      
        return 404
    return None


def _public_error(status):
    if status == 404:
        return 404, "Data not found."
    if status == 429:
        return 429, "Too many requests. Please try again shortly."
    if status in (500, 502, 503, 504):
        return 503, "Data source is temporarily unavailable."
    return 502, "Data source error."


def _run(operation, what):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return operation()
        except (APIError, httpx.HTTPError) as exc:
            status = _status_of(exc)
            if status in RETRY_STATUSES and attempt < MAX_ATTEMPTS:
                wait = 0.5 * 2 ** (attempt - 1)        # 0.5s, 1s, 2s
                log.warning("%s failed (%s), retry %d in %.1fs", what, exc, attempt, wait)
                time.sleep(wait)
                continue
            log.error("%s failed: %r", what, exc)
            raise DataSourceError(*_public_error(status)) from exc


#cache 
_cache = {}


def _cached(key, loader):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_SECONDS:
        return hit[1]
    value = loader()                    
    _cache[key] = (time.time(), value)
    return value


#queries
def fetch_all(table, columns="*"):
    def load():
        rows, start, page_size = [], 0, 1000
        while True:
            end = start + page_size - 1                 
            res = _run(
                lambda: get_client().table(table).select(columns)
                        .order("id").range(start, end).execute(),
                f"fetch {table}[{start}:{end}]",
            )
            batch = res.data or []
            rows.extend(batch)
            if len(batch) < page_size:                  
                return rows
            start += page_size

    return _cached(("rows", table, columns), load)


def _count(filters=None):
    def run():
        query = get_client().table("pull_requests").select("id", count="exact")
        if filters:
            query = filters(query)
        return query.limit(1).execute().count

    return _run(run, "count pull_requests")


def get_pr_stats():
    def load():
        return {
            "open": _count(lambda q: q.eq("state", "open")),
            "rejected": _count(lambda q: q.eq("state", "closed").is_("merged_at", "null")),
            "merged": _count(lambda q: q.not_.is_("merged_at", "null")),
        }

    return _cached(("pr_stats",), load)