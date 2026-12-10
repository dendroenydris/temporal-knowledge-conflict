"""Year-by-year history support tiers (annual-support-v3): applicable, incumbent, and uncertain holders."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SUPPORT_VERSION = "annual-support-v3"
APPLICABILITY_VERSION = "annual-applicability-v3"
TIERS = ("primary", "incumbent")


@dataclass(frozen=True)
class YearSupport:
    applicable: tuple[str, ...]
    uncertain: tuple[str, ...]
    incumbent: tuple[str, ...]


@dataclass(frozen=True)
class HistorySupport:
    history_id: str
    subject_id: str
    property_pid: str
    years: dict[int, YearSupport]
    holders: tuple[str, ...]            # every holder of the history's statements, in or out of the window
    intervals: dict = field(default_factory=dict)   # holder -> [{"start", "end", ...}] tenure intervals
    handovers: tuple = ()               # sorted (year, outgoing, incoming); half years between annual singletons
    labels: dict = field(default_factory=dict)          # holder -> statement label
    identity_aliases: dict = field(default_factory=dict)  # holder -> {"canonical", "aliases"}
    window: tuple = (None, None)        # (year_start, year_end) of the timeline
    subject_surface: str | None = None  # the subject's name as questions ask it

    def applicability(self, year: int, tier: str = "primary") -> dict:
        """Applicable and uncertain holders of one year under `primary` or `incumbent` tier."""
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        s = self.years.get(int(year))
        if s is None:
            return unevaluable(tier)
        applicable, incumbent = set(s.applicable), set(s.incumbent)
        uncertain = set(s.uncertain) | incumbent
        if tier == "incumbent":
            applicable |= incumbent
            uncertain -= incumbent
        return {"oracle_version": APPLICABILITY_VERSION, "applicable_ids": sorted(applicable),
                "uncertain_ids": sorted(uncertain - applicable), "evaluable": bool(applicable), "tier": tier}

    def observed_runs(self, tier: str = "primary") -> int:
        """Number of contiguous runs under `tier` (single-year {old, new} handovers allowed); 0 if unreconstructable."""
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        observed = [(year, set(s.applicable) | set(s.uncertain) | set(s.incumbent))
                    for year, s in sorted(self.years.items()) if s.applicable or (tier == "incumbent" and s.incumbent)]
        if not observed or observed[-1][0] - observed[0][0] + 1 != len(observed):
            return 0
        holders = [qs for _, qs in observed]
        for i, qs in enumerate(holders):
            if len(qs) > 1 and not (0 < i < len(holders) - 1 and len(holders[i - 1]) == len(holders[i + 1]) == 1
                                    and holders[i - 1] != holders[i + 1] and qs == holders[i - 1] | holders[i + 1]):
                return 0
        singles = [next(iter(qs)) for qs in holders if len(qs) == 1]
        return sum(1 for i, q in enumerate(singles) if i == 0 or singles[i - 1] != q)


def unevaluable(tier: str = "primary") -> dict:
    """Applicability of a year the support file does not have."""
    return {"oracle_version": APPLICABILITY_VERSION, "applicable_ids": [], "uncertain_ids": [], "evaluable": False,
            "tier": tier}


def read_support(path) -> dict[str, HistorySupport]:
    """history_id -> HistorySupport for every row of a support file; rows without dated tiers are refused."""
    out = {}
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("support_version") != SUPPORT_VERSION:
                    raise ValueError(f"{path}: {row.get('fact_id')} is not a {SUPPORT_VERSION} row")
                support = history_support(row)
                out[support.history_id] = support
    return out


def history_support(row: dict) -> HistorySupport:
    years = {int(s["year"]): YearSupport(tuple(s["object_qids"]), tuple(s.get("uncertain_qids", [])),
                                         tuple(s.get("incumbent_qids", []))) for s in row["states"]}
    holders = sorted(set(row.get("statement_holders", {})) |
                     {q for y in years.values() for q in (*y.applicable, *y.uncertain, *y.incumbent)})
    dated = {y: set(s.applicable) for y, s in years.items()}
    intervals = _intervals(row, holders, dated)
    return HistorySupport(row.get("history_id") or "layer1:" + row["fact_id"], row["subject_qid"], row["property_pid"], years, tuple(holders),
                          intervals, tuple(_handovers(intervals, dated)), dict(row.get("statement_holders", {})),
                          dict(row.get("identity_aliases", {})), (row.get("year_start"), row.get("year_end")),
                          row.get("subject_label"))


def _intervals(row, holders, dated):
    """Statement tenures; a holder without statements gets runs of its dated years."""
    intervals = defaultdict(list)
    for st in row.get("statements", []):
        start, end = st.get("start", {}), st.get("end", {})
        intervals[st["object_qid"]].append({"start": start.get("lo"), "end": end.get("hi"),
                                            "start_evidence": start, "end_evidence": end})
    for q in holders:
        if q in intervals:
            continue
        for y in sorted(y for y, qs in dated.items() if q in qs):
            if intervals[q] and intervals[q][-1]["end"] == y - 1:
                intervals[q][-1]["end"] = y
            else:
                intervals[q].append({"start": y, "end": y, "coverage": "annual_only"})
    return dict(intervals)


def _handovers(intervals, dated):
    """Tenure end/start handovers plus unexplained half-year boundaries between adjacent singletons."""
    out = set()
    for outgoing, spans in intervals.items():
        for span in spans:
            end = span["end"]
            if end is None:
                continue
            for incoming, spans2 in intervals.items():
                if incoming != outgoing and any(s["start"] == end for s in spans2) and end in dated:
                    out.add((end, outgoing, incoming))
    for y in sorted(dated):
        prev = dated.get(y - 1, set())
        if len(prev) == len(dated[y]) == 1 and prev != dated[y]:
            o, i = next(iter(prev)), next(iter(dated[y]))
            if not any(a == o and b == i and abs(t - y) <= 1 for t, a, b in out):
                out.add((y - .5, o, i))
    return sorted(out)


def run_counts(supports: dict[str, HistorySupport], tier: str = "primary") -> dict[str, int]:
    """history_id -> number of observed runs under `tier`, for every history with annual support."""
    return {h: s.observed_runs(tier) for h, s in sorted(supports.items()) if s.years}


def memberships(supports: dict[str, HistorySupport]) -> dict[str, list[dict]]:
    """holder -> the histories (subject, relation) it belongs to, in support-file order."""
    out = defaultdict(list)
    for s in supports.values():
        for q in s.holders:
            out[q].append({"history_id": s.history_id, "subject_id": s.subject_id, "property_pid": s.property_pid})
    return dict(out)


def identity_names(supports: dict[str, HistorySupport]) -> dict[str, dict]:
    """holder -> {"canonical", "aliases"} merged across histories (first canonical, else last statement label)."""
    labels, out = {}, {}
    for s in supports.values():
        labels.update(s.labels)
        for q, entry in s.identity_aliases.items():
            prev = out.setdefault(q, {"canonical": entry.get("canonical"), "aliases": []})
            prev["aliases"] = list(dict.fromkeys(prev["aliases"] + entry.get("aliases", [])))
    for q, label in labels.items():
        out.setdefault(q, {"canonical": None, "aliases": []})
        if not out[q]["canonical"]:
            out[q]["canonical"] = label
    return out
