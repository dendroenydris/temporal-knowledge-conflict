"""Wikidata support tiers: dated (`applicable`), open-ended (`incumbent`), and unexcluded (`uncertain`) holders per year.
Normalizes Wikidata claims and extends the identity dictionary."""
from __future__ import annotations

import json
from collections import defaultdict

from src.data.aliases import answer_key, apply_alias_policy, audit_collisions
from src.data.bundle import identity_catalog
from src.data.history import SUPPORT_VERSION
from src.data.timelines import evidence_sentence

ADDITIVE_PIDS = frozenset({"P463", "P102", "P127", "P108", "P54"})
SUCCESSOR_QUALIFIERS = ("P1366", "P156")      # replaced by / followed by
PREDECESSOR_QUALIFIERS = ("P1365", "P155")    # replaces / follows


def _value(snak: dict, side: str, marginal_rule: bool = True) -> dict | None:
    value = (snak.get("datavalue") or {}).get("value") or {}
    time, precision = value.get("time"), value.get("precision")
    if not isinstance(time, str) or not isinstance(precision, int):
        return None
    sign = -1 if time.startswith("-") else 1
    parts = time.lstrip("+-").split("T")[0].split("-")
    try:
        year, month, day = sign * int(parts[0]), int(parts[1]), int(parts[2])
    except (ValueError, IndexError):
        return None
    if precision >= 9:
        lo = hi = year
    elif precision == 8:
        lo = year - year % 10
        hi = lo + 9
    elif precision == 7:
        lo = 100 * ((year - 1) // 100) + 1
        hi = lo + 99
    else:
        return None
    marginal = marginal_rule and precision >= 11 and (month, day) == ((1, 1) if side == "end" else (12, 31))
    certain = (lo - 1 if marginal else lo) if side == "end" else (hi + 1 if marginal else hi)
    date = (year, month if precision >= 10 else 0, day if precision >= 11 else 0) if precision >= 9 else None
    return {"lo": lo, "hi": hi, "certain": certain, "date": date}


def _endpoint(values: list[dict] | None, side: str) -> dict:
    """Envelope of one temporal qualifier: {"kind": absent|unknown|none|value, ...}."""
    if not values:
        return {"kind": "absent"}
    parsed, unknown, none = [], False, False
    for snak in values:
        if snak.get("snaktype") == "somevalue":
            unknown = True
        elif snak.get("snaktype") == "novalue":
            none = True
        else:
            v = _value(snak, side)
            if v is None:
                unknown = True
            else:
                parsed.append(v)
    if parsed and not (unknown or none):
        lo, hi = min(v["lo"] for v in parsed), max(v["hi"] for v in parsed)
        # certain only where every value agrees: the latest certain start, the earliest certain end
        certain = max(v["certain"] for v in parsed) if side == "start" else min(v["certain"] for v in parsed)
        dates = {v["date"] for v in parsed}
        return {"kind": "value", "lo": lo, "hi": hi, "certain": certain, "year_precise": lo == hi and certain == lo,
                "date": next(iter(dates)) if len(dates) == 1 else None}
    if none and not unknown and not parsed:
        return {"kind": "none"}
    return {"kind": "unknown"}


def _qids(values: list[dict] | None) -> list[str]:
    return sorted({v["id"] for s in values or []
                   if isinstance(v := (s.get("datavalue") or {}).get("value"), dict) and isinstance(v.get("id"), str)})


def normalize_claim(claim: dict) -> dict | None:
    """A wbgetentities claim as a statement, or None (deprecated / non-entity value)."""
    if claim.get("rank") == "deprecated":
        return None
    value = ((claim.get("mainsnak") or {}).get("datavalue") or {}).get("value")
    qid = value.get("id") if isinstance(value, dict) else None
    if not isinstance(qid, str) or not qid.startswith("Q"):
        return None
    quals = claim.get("qualifiers") or {}
    points = [p for p in (_value(s, "start", marginal_rule=False) for s in quals.get("P585", [])
                          if s.get("snaktype", "value") == "value") if p]
    return {"object_qid": qid, "rank": claim.get("rank", "normal"), "statement_id": claim.get("id", ""),
            "start": _endpoint(quals.get("P580"), "start"), "end": _endpoint(quals.get("P582"), "end"),
            "points": [{"lo": p["lo"], "hi": p["hi"]} for p in points],
            "replaced_by": sorted({q for k in SUCCESSOR_QUALIFIERS for q in _qids(quals.get(k))}),
            "replaces": sorted({q for k in PREDECESSOR_QUALIFIERS for q in _qids(quals.get(k))})}


def existence_window(claims: dict, window: tuple[int, int]) -> dict:
    """{"lo", "hi", "lo_source", "hi_source"} from inception/birth (earliest) and dissolution/death (latest)."""
    def years(pids, side):
        out = []
        for pid in pids:
            for c in claims.get(pid, []):
                if c.get("rank") == "deprecated":
                    continue
                v = _value(c.get("mainsnak", {}), side, marginal_rule=False)
                if v:
                    out.append(v["lo"] if side == "start" else v["hi"])
        return out
    lo, hi = years(("P571", "P569"), "start"), years(("P576", "P570"), "end")
    return {"lo": min(lo) if lo else window[0], "hi": max(hi) if hi else window[1],
            "lo_source": "P571/P569" if lo else "window", "hi_source": "P576/P570" if hi else "window"}


def _core(st: dict) -> tuple[set[int], set[int]]:
    """(dated years, possible-only years) of one statement, before continuation."""
    s, e = st["start"], st["end"]
    C, P = set(), set()
    if s["kind"] == "value" and e["kind"] == "value":
        inconsistent = (s["lo"] > e["hi"] or (s["lo"] == s["hi"] == e["lo"] == e["hi"] and s.get("date")
                                              and e.get("date") and s["date"] > e["date"]))
        if not inconsistent:
            C = set(range(s["certain"], e["certain"] + 1))
        P = set(range(min(s["lo"], e["lo"]), max(s["hi"], e["hi"]) + 1)) - C
    elif s["kind"] == "value" or e["kind"] == "value":
        v = s if s["kind"] == "value" else e
        if v.get("year_precise"):
            C = {v["lo"]}
        P = set(range(v["lo"], v["hi"] + 1)) - C
    for p in st.get("points", []):
        if p["lo"] == p["hi"]:
            C.add(p["lo"])
        else:
            P |= set(range(p["lo"], p["hi"] + 1))
    return C, P - C


def annual_support(statements: list[dict], *, pid: str, existence: dict | None,
                   window: tuple[int, int]) -> dict[int, dict[str, set]]:
    """{year: {"applicable", "incumbent", "uncertain"}} (disjoint holder sets) for years where any is non-empty."""
    w0, w1 = window
    e_lo = max(w0, (existence or {}).get("lo", w0))
    e_hi = min(w1, (existence or {}).get("hi", w1))
    additive = pid in ADDITIVE_PIDS
    cores = [(st, *_core(st)) for st in statements]
    dated_by = defaultdict(set)
    for st, C, _ in cores:
        for y in C:
            if e_lo <= y <= e_hi:
                dated_by[y].add(st["object_qid"])
    succession = {(st["object_qid"], x) for st in statements for x in st["replaced_by"]}
    succession |= {(x, st["object_qid"]) for st in statements for x in st["replaces"]}
    starts, ends = defaultdict(list), defaultdict(list)
    for st in statements:
        if st["start"]["kind"] == "value":
            starts[st["object_qid"]].append(st["start"])
        if st["end"]["kind"] == "value":
            ends[st["object_qid"]].append(st["end"])
    A, I, U = defaultdict(set), defaultdict(set), defaultdict(set)
    span = lambda a, b: range(max(a, e_lo), min(b, e_hi) + 1)
    for st, C, P in cores:
        o, s, e = st["object_qid"], st["start"], st["end"]
        for y in C:
            (A if e_lo <= y <= e_hi else U)[y].add(o)
        for y in P:
            if e_lo <= y <= e_hi:
                U[y].add(o)
        if s["kind"] == "value" and e["kind"] != "value":          # open or unknown end
            after = s["hi"]
            succ = [v for (p, x) in succession if p == o for v in starts[x] if v["lo"] > after]
            stop = min((v["hi"] for v in succ), default=None)
            handover = min((v["lo"] for v in succ), default=None)
            last = stop if stop is not None else e_hi
            contested = None if additive else min((y for y in dated_by if after < y <= last and dated_by[y] - {o}),
                                                  default=None)
            for y in span(after + 1, last):
                if e["kind"] == "unknown" or (contested is not None and y >= contested) or \
                        (handover is not None and y >= handover):
                    U[y].add(o)
                else:
                    I[y].add(o)
        elif e["kind"] == "value" and s["kind"] != "value":        # open or unknown start
            before = e["lo"]
            pred = [v for (p, x) in succession if x == o for v in ends[p] if v["hi"] < before]
            first = max((v["lo"] for v in pred), default=None)
            for y in span(first if first is not None else e_lo, before - 1):
                U[y].add(o)
        elif s["kind"] != "value" and e["kind"] != "value":        # undated or points only
            for y in span(e_lo, e_hi):
                U[y].add(o)
    out = {}
    for y in range(w0, w1 + 1):
        a = A.get(y, set())
        i = I.get(y, set()) - a
        u = U.get(y, set()) - a - i
        if a or i or u:
            out[y] = {"applicable": a, "incumbent": i, "uncertain": u}
    return out


def _label(qid, labels):
    lbl = labels.get(qid) or ""
    return qid if not lbl or (lbl.startswith("Q") and lbl[1:].isdigit()) else lbl


def support_row(row: dict, entities: dict, *, years: range) -> dict:
    """One v1 timeline row rebuilt under the support tiers (same keys, plus statements, existence and holders)."""
    window = (years.start, years.stop - 1)
    qid, pid = row["subject_qid"], row["property_pid"]
    entity = entities.get(qid)
    out = {k: v for k, v in row.items() if k not in ("states", "change_years", "n_changes", "v2_provenance")}
    if entity is None or "claims" not in entity:
        out.update(year_start=None, year_end=None, states=[], change_years=[], n_changes=0,
                   support_version=SUPPORT_VERSION, existence={}, statements=[], statement_holders={},
                   v3_provenance={"subject_in_cache": False, "lastrevid": None})
        return out
    claims = entity["claims"]
    statements = [s for s in (normalize_claim(c) for c in claims.get(pid, [])) if s]
    existence = existence_window(claims, window)
    labels = {s["object_qid"]: entities.get(s["object_qid"], {}).get("labels", {}).get("en", {}).get("value", "")
              for s in statements}
    support = annual_support(statements, pid=pid, existence=existence, window=window)
    states, change_years, prev = [], [], []
    for y in sorted(support):
        sets = {k: sorted(v) for k, v in support[y].items()}
        objs = [_label(q, labels) for q in sets["applicable"]]
        changed = objs != prev and bool(prev)
        if changed:
            change_years.append(y)
        states.append({"year": y, "objects": objs, "object_qids": sets["applicable"], "changed_from_prev": changed,
                       "incumbent_qids": sets["incumbent"],
                       "incumbent_objects": [_label(q, labels) for q in sets["incumbent"]],
                       "uncertain_qids": sets["uncertain"],
                       "uncertain_objects": [_label(q, labels) for q in sets["uncertain"]],
                       "evidence_text": evidence_sentence(row["subject_label"], row["property_label"], objs[0], y)
                       if objs else "",
                       "source_url": f"https://www.wikidata.org/wiki/{qid}"})
        if objs:
            prev = objs
    out.update(year_start=states[0]["year"] if states else None, year_end=states[-1]["year"] if states else None,
               states=states, change_years=change_years, n_changes=len(change_years),
               support_version=SUPPORT_VERSION, existence=existence, statements=statements,
               statement_holders={q: labels[q] or q for q in sorted({s["object_qid"] for s in statements})},
               v3_provenance={"subject_in_cache": True, "lastrevid": entity.get("lastrevid"),
                              "statement_ids": sorted(s["statement_id"] for s in statements),
                              "deprecated_dropped": sum(c.get("rank") == "deprecated" for c in claims.get(pid, []))})
    return out


def build_support(v1_rows: list[dict], entities: dict, *, years: range) -> list[dict]:
    return [support_row(r, entities, years=years) for r in v1_rows]


def holder_catalog(support_rows: list[dict], *, contract_version: str) -> dict[str, dict]:
    """qid -> {"canonical", "aliases", "scorer_eligible_aliases"} over every support-file holder under the global alias policy."""
    histories = []
    for row in support_rows:
        if not row["states"]:
            continue
        flat = [{"year": s["year"], "objects": s["objects"] + s["incumbent_objects"] + s["uncertain_objects"],
                 "object_qids": s["object_qids"] + s["incumbent_qids"] + s["uncertain_qids"]} for s in row["states"]]
        flat += [{"year": None, "objects": [lab], "object_qids": [q]} for q, lab in sorted(row["statement_holders"].items())]
        catalog = identity_catalog(flat, row.get("identity_aliases") or {})
        histories.append({"history_id": "layer1:" + row["fact_id"], "observed_identities": list(catalog.values())})
    histories.sort(key=lambda h: h["history_id"])
    apply_alias_policy(histories, [], audit_collisions(histories, contract_version=contract_version))
    out = {}
    for row in support_rows:
        for q, lab in row.get("statement_holders", {}).items():
            out.setdefault(q, {"canonical": lab, "aliases": [lab], "scorer_eligible_aliases": []})
    out.update({i["object_id"]: i for h in histories for i in h["observed_identities"]})
    return out


def extend_dictionary(dictionary: dict, support_rows: list[dict], history_ids, *, contract_version: str) -> dict:
    """Extend dictionary with missing holders of history_ids, marking newly colliding aliases ambiguous."""
    catalog = holder_catalog(support_rows, contract_version=contract_version)
    by_history = {"layer1:" + r["fact_id"]: r for r in support_rows}
    holders = {}
    for h in sorted(history_ids):
        r = by_history[h]
        qs = set(r.get("statement_holders", {})) | {q for s in r["states"] for k in
                                                     ("object_qids", "uncertain_qids", "incumbent_qids") for q in s.get(k, [])}
        holders.update({q: catalog[q] for q in sorted(qs)})
    d = json.loads(json.dumps(dictionary))
    for qid, ident in sorted(holders.items()):
        if qid in d["identities"]:
            continue
        d["identities"][qid] = {"canonical": ident["canonical"],
                                "aliases": sorted(set(ident.get("aliases", [])) | {ident["canonical"]})}
        for surface in ident.get("scorer_eligible_aliases", []):
            alias = answer_key(surface)
            if not alias:
                continue
            if alias in d["ambiguous_aliases"]:
                d["ambiguous_aliases"][alias] = sorted(set(d["ambiguous_aliases"][alias]) | {qid})
            elif alias in d["alias_to_identity"] and d["alias_to_identity"][alias] != qid:
                d["ambiguous_aliases"][alias] = sorted({d["alias_to_identity"].pop(alias), qid})
            else:
                d["alias_to_identity"][alias] = qid
    return d


def dictionary_bytes(d: dict) -> bytes:
    return json.dumps(d, ensure_ascii=False, sort_keys=True).encode("utf-8")
