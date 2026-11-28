"""Serial JSON requests to Wikimedia APIs."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RETRYABLE = {429, 500, 502, 503, 504}


def _retry_after(headers) -> float:
    value = headers.get("Retry-After", "").strip() if headers else ""
    if value.isascii() and value.isdecimal():
        return int(value)
    try:
        date = parsedate_to_datetime(value)
    except (ValueError, OverflowError):
        return 0
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return (date - datetime.now(timezone.utc)).total_seconds()


class Client:
    def __init__(self, *, user_agent: str, min_interval_s: float):
        self.headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self.min_interval_s = min_interval_s
        self.next_start = time.monotonic()

    def get(self, url: str, *, service: str, timeout: int, allow_404: bool = False) -> dict:
        request = Request(url, headers=self.headers)
        attempts = 4
        for attempt in range(attempts):
            time.sleep(max(0.0, self.next_start - time.monotonic()))
            self.next_start = time.monotonic() + self.min_interval_s
            headers = None
            try:
                with urlopen(request, timeout=timeout) as response:
                    status, headers = response.status, response.headers
                    body = json.load(response)
            except HTTPError as exc:
                exc.close()
                if allow_404 and exc.code == 404:
                    return {"http_status": 404, "body": {}}
                if exc.code not in RETRYABLE:
                    raise RuntimeError(f"{service} request failed: {exc}") from exc
                reason, headers = str(exc), exc.headers
            except (URLError, TimeoutError) as exc:
                reason = str(exc)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{service} returned invalid JSON: {exc}") from exc
            else:
                error = body.get("error")
                if error is None:
                    return {"http_status": status, "body": body}
                if error.get("code") != "maxlag":
                    raise RuntimeError(f"{service} API error: {error}")
                reason = f"maxlag: {error.get('info', '')}"
            if attempt == attempts - 1:
                raise RuntimeError(f"{service} request failed after {attempts} attempts: {reason}")
            delay = max(_retry_after(headers), 5 * 2 ** attempt)
            self.next_start = max(self.next_start, time.monotonic() + delay)
            print(f"{service} retry {attempt + 1}/{attempts - 1}: {reason}; waiting {delay:g}s",
                  file=sys.stderr, flush=True)
