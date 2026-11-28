"""Read the fact and subject snapshot used by the offline data build."""
from __future__ import annotations

import csv
import json

FACT_FIELDS = (
    "fact_id", "subject_qid", "subject_label", "property_pid", "property_label", "domain",
    "year_start", "year_end", "states", "change_years", "n_changes", "wikipedia_title",
    "distractors", "source", "identity_aliases",
)
SUPPORT_SHARED = tuple(k for k in FACT_FIELDS if k not in ("states", "change_years", "n_changes"))
NAME_TABLES = ("holder", "lenient", "conflict")


def _observed(row, fields):
    out = {key: row[key] for key in fields}
    out["identity_aliases"] = {entry["qid"]: {k: v for k, v in entry.items() if k != "qid"}
                               for entry in row["identity_aliases"]}
    return out


def observations(facts):
    return [_observed(row, FACT_FIELDS) for row in facts]


def support_rows(facts):
    rows = []
    for row in facts:
        support = row["support"]
        holders = {h["qid"]: h["label"] for h in support["statement_holders"]}
        rows.append({**_observed(row, SUPPORT_SHARED), **support, "statement_holders": holders})
    return rows


def subject_popularity(path, facts):
    """Combine the numeric measurements with the recorded sitelink context."""
    with open(path, newline="", encoding="utf-8") as handle:
        values = {r["subject_id"]: r["median_daily_views_2022"] for r in csv.DictReader(handle)}
    out = {}
    for row in facts:
        qid = row["subject_qid"]
        if qid in out:
            continue
        value = values[qid]
        context = row.get("pageviews_context", {})
        title = context.get("enwiki_title", row["wikipedia_title"])
        status = context.get("status", "complete" if value else "no_enwiki_sitelink")
        out[qid] = title, status, float(value) if value else None
    return out


def pack_names(tables):
    """Keep each ordered name variant once, even when several tables share it."""
    groups = {}
    for table, data in tables.items():
        names = {}
        if "labels" in data:
            names["labels"] = [{"language": lang, "value": label["value"]}
                               for lang, label in data["labels"].items()]
        if "aliases" in data:
            names["aliases"] = [{"language": lang, "values": [a["value"] for a in aliases]}
                                for lang, aliases in data["aliases"].items()]
        if data.get("missing"):
            names["missing"] = True
        key = json.dumps(names, ensure_ascii=False)
        groups.setdefault(key, {"tables": [], **names})["tables"].append(table)
    return list(groups.values())


def _unpack_names(entry):
    named = {}
    if "labels" in entry:
        named["labels"] = {r["language"]: {"value": r["value"]} for r in entry["labels"]}
    if "aliases" in entry:
        named["aliases"] = {r["language"]: [{"value": value} for value in r["values"]]
                             for r in entry["aliases"]}
    if entry.get("missing"):
        named["missing"] = True
    return named


def metadata(facts):
    names = {table: {} for table in NAME_TABLES}
    popularity = {}
    for row in facts:
        for holder in row.get("holder_metadata", []):
            qid = holder["qid"]
            for entry in holder.get("names", []):
                value = _unpack_names(entry)
                for table in entry["tables"]:
                    names[table][qid] = value
            if "popularity" in holder:
                popularity[qid] = {"qid": qid, **holder["popularity"]}
    files = {f"names/{table}.json": (json.dumps({"names": {"entities": rows}}, ensure_ascii=False) + "\n").encode()
             for table, rows in names.items()}
    files["holder-popularity.jsonl"] = "".join(
        json.dumps(popularity[q], sort_keys=True) + "\n" for q in sorted(popularity)).encode()
    return files
