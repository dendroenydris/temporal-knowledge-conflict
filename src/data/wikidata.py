"""Live Wikidata entity requests."""
from __future__ import annotations

from typing import Callable
from urllib.parse import urlencode

from src.data.wikimedia import Client

Source = Callable[[dict], dict]


def live_source(*, api_url: str, client: Client, maxlag: int) -> Source:
    def get(params: dict) -> dict:
        query = urlencode({**params, "maxlag": maxlag})
        return client.get(f"{api_url}?{query}", service="Wikidata", timeout=120)["body"]
    return get


def fetch_entities(source: Source, qids: list[str], *, props: str, batch_size: int,
                   clock: Callable[[], str] | None = None, languages: str | None = "en") -> tuple[dict, dict]:
    """Fetch entities in batches, dropping missing ones; returns (qid -> entity, qid -> batch stamp)."""
    batch_size = min(batch_size, 50)
    if batch_size < 1:
        raise ValueError("Wikidata batch size must be positive")
    entities, fetched_at = {}, {}
    for i in range(0, len(qids), batch_size):
        batch = qids[i:i + batch_size]
        stamp = clock() if clock else None
        params = {"action": "wbgetentities", "format": "json", "ids": "|".join(batch), "props": props}
        if languages is not None:
            params.update(languages=languages, languagefallback="1")
        result = source(params)
        for qid, entity in result.get("entities", {}).items():
            if "missing" not in entity:
                entities[qid] = entity
                if clock:
                    fetched_at[qid] = stamp
    return entities, fetched_at
