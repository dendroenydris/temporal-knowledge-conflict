"""Refresh the fixed subject/property inventory from Wikidata and Wikimedia."""
from __future__ import annotations

from statistics import mean

from src.data import applicability, cohort, package, timelines, wikidata
from src.data.wikimedia import Client


def _title(entity):
    return entity.get("sitelinks", {}).get("enwiki", {}).get("title", "")


def fetch_snapshot(inventory, config):
    client = Client(user_agent=config["user_agent"], min_interval_s=config["min_interval_s"])
    source = wikidata.live_source(api_url=config["api_url"], client=client, maxlag=config["maxlag"])
    years = range(config["year_start"], config["year_end"] + 1)
    batch_size = config["batch_size"]
    subjects = sorted({q for q, _ in inventory})
    entities, _ = wikidata.fetch_entities(source, subjects, props="info|labels|aliases|claims|sitelinks",
                                        batch_size=batch_size, languages=None)
    claims = {(q, pid): entities.get(q, {}).get("claims", {}).get(pid, []) for q, pid in inventory}
    was_holder = {q for group in claims.values() for c in group
                  if (q := timelines.claim_qid(c.get("mainsnak", {})))}
    holder_entities, _ = wikidata.fetch_entities(source, sorted(was_holder - entities.keys()),
                                                props="labels|aliases|sitelinks", batch_size=batch_size, languages=None)
    entities.update(holder_entities)
    rows = []
    for q, pid in inventory:
        entity = entities.get(q, {})
        label, domain = config["properties"][pid]
        row = {"fact_id": f"{q}_{pid}", "subject_qid": q, "subject_label": timelines.entity_label(entity, q),
               "property_pid": pid, "property_label": label, "domain": domain,
               "wikipedia_title": _title(entity), "source": "wikidata_live",
               "distractors": [], "identity_aliases": []}
        observed = timelines.observations(row, claims[q, pid], entities, years=years)
        if observed:
            rows.append(observed)
    if not rows:
        raise ValueError("Wikidata produced no histories for the requested inventory")

    owners, subject_rows = {}, {}
    for row in rows:
        support = applicability.support_row(row, entities, years=years)
        row["support"] = {k: v for k, v in support.items()
                          if k not in package.SUPPORT_SHARED or k in ("year_start", "year_end")}
        row["support"]["statement_holders"] = [{"qid": q, "label": lab} for q, lab in support["statement_holders"].items()]
        holders = set(support["statement_holders"]) | {q for state in row["states"] for q in state["object_qids"]}
        for q in sorted(holders):
            entity = entities.get(q, {})
            aliases = [a["value"] for a in entity.get("aliases", {}).get("en", ())]
            row["identity_aliases"].append({"qid": q, "canonical": timelines.entity_label(entity, q),
                                            "aliases": aliases, "source": "wikidata"})
            owners.setdefault(q, row)
        subject_rows.setdefault(row["subject_qid"], row)

    pageviews = cohort.live_pageviews(client=client)
    subject_values = []
    for q, row in sorted(subject_rows.items()):
        title = row["wikipedia_title"]
        status, value = cohort.popularity(pageviews(q, title)) if title else ("no_enwiki_sitelink", None)
        if title and value is None:
            row["pageviews_context"] = {"status": status}
        subject_values.append({"subject_id": q, "median_daily_views_2022": value})

    for q, row in sorted(owners.items()):
        entity = entities.get(q, {})
        name = {k: entity[k] for k in ("labels", "aliases") if k in entity}
        if "labels" not in name:
            name["missing"] = True
        metadata = {"qid": q, "names": package.pack_names(dict.fromkeys(package.NAME_TABLES, name))}
        title = _title(entity)
        if title:
            record = pageviews(q, title)
            status, _ = cohort.popularity(record)
            if status == "complete":
                value = mean(item["views"] for item in record["body"]["items"])
                metadata["popularity"] = {"pageviews_monthly_mean": value, "status": status, "title": title}
        row.setdefault("holder_metadata", []).append(metadata)
    return rows, subject_values
