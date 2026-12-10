"""Convert released annual clozes, preserving release order within each history."""
from collections import Counter, defaultdict

from src.data import aliases
from src.data.history import SUPPORT_VERSION, history_support
from src.utils.formats import json_bytes, jsonl_bytes

RELATIONS = {
    "P54": ("plays for", "played for"), "P39": ("holds the position of", "held the position of"),
    "P108": ("works for", "worked for"), "P102": ("is a member of the", "was a member of the"),
    "P286": ("is the head coach of", "had as its head coach"), "P69": ("attended", "attended"),
    "P488": ("is the chair of", "had as its chair"), "P127": ("is owned by", "was owned by"),
    "P6": ("is the head of the government of", "had as its head of government"),
}
INVERSE = {"P286", "P488", "P6"}
POSITION_HOLDER = "P39_inverse"
POSITION_PREFIX = "the position of "


def convert(rows_by_split, *, position_holders=False):
    groups, names, owners = {}, {}, {}
    for split, r in ((s, row) for s, rows in rows_by_split.items() for row in rows):
        subject, pid, year = r["id"].split("_")
        year = int(year)
        phrase, _ = RELATIONS[pid]
        left, right = (f"_X_ {phrase} ", ".") if pid in INVERSE else ("", f" {phrase} _X_.")
        query = r["query"]
        if not query.startswith(left) or not query.endswith(right):
            raise ValueError(f"unrecognized TempLAMA template: {query!r}")
        surface = query[len(left):-len(right)]
        h = f"templama:{subject}_{pid}"
        if owners.setdefault(h, split) != split:
            raise ValueError(f"TempLAMA history {h} occurs in both {owners[h]} and {split}")
        label, years = groups.setdefault((h, subject, pid), (surface, {}))
        if int(r["date"]) != year or r["relation"] != pid or not 2010 <= year <= 2020 or label != surface or not surface:
            raise ValueError(f"inconsistent TempLAMA row {r['id']}")
        gold = years.setdefault(year, set())
        for a in r["answer"] if isinstance(r["answer"], list) else [r["answer"]]:
            q, name = a["wikidata_id"], a["name"]
            if not name.strip():
                raise ValueError(f"empty name for {q}")
            names.setdefault(q, dict(canonical=name, aliases=set()))["aliases"].update([name, *a.get("aliases", [])])
            gold.add(q)
        if not gold:
            raise ValueError(f"empty gold set for {r['id']}")
    predicates = {pid: past for pid, (_, past) in RELATIONS.items()}
    if position_holders:
        reverse = defaultdict(lambda: defaultdict(set))
        for (_, person, pid), (surface, years) in groups.items():
            if pid == "P39":
                names.setdefault(person, dict(canonical=surface, aliases=set()))["aliases"].add(surface)
                for year, gold in years.items():
                    for position in gold:
                        reverse[position][year].add(person)
        predicates[POSITION_HOLDER] = "was held by"
        for position, years in sorted(reverse.items()):
            h = f"templama:{position}_{POSITION_HOLDER}"
            groups[h, position, POSITION_HOLDER] = (names[position]["canonical"], dict(sorted(years.items())))
    for d in names.values():
        d["aliases"] = sorted(d["aliases"] - {d["canonical"]})

    support, inventory, schedule, histories = [], [], [], []
    counts = {pid: Counter() for pid in predicates}
    for (h, subject, pid), (surface, years) in groups.items():
        ids = sorted(set.union(*years.values()))
        row = dict(history_id=h, fact_id=f"{subject}_{pid}", subject_qid=subject, subject_label=surface,
                   property_pid=pid, support_version=SUPPORT_VERSION, year_start=2010, year_end=2020,
                   statement_holders={q: names[q]["canonical"] for q in ids}, identity_aliases={q: names[q] for q in ids},
                   states=[dict(year=y, object_qids=sorted(g)) for y, g in years.items()])
        support.append(row)
        oracle = history_support(row)
        inventory.append(dict(history_id=h, subject_id=subject, property_pid=pid, foils=[],
                              historical=[dict(candidate_id=q, **names[q]) for q in ids]))
        histories.append(dict(history_id=h, observed_identities=[dict(object_id=q, **names[q]) for q in ids]))
        prefix = POSITION_PREFIX if pid == POSITION_HOLDER else ""
        for year in years:
            sid = f"{h}:{year}"
            schedule.append(dict(history_id=h, subject_id=subject, subject_surface=surface, property_pid=pid,
                                 year=year, state_id=sid, prompt_id=f"{sid}:P0", template_id="P0",
                                 text=f"In {year}, {prefix}{surface} {predicates[pid]}", applicability=oracle.applicability(year),
                                 **({"subject_prefix": prefix} if prefix else {})))
        single = Counter(next(iter(g)) for g in years.values() if len(g) == 1)
        n = single.total()
        counts[pid].update(groups=1, years=len(years), singleton_years=n, set_valued_years=len(years) - n,
                           changing_groups=int(len(single) > 1), candidate_pairs=sum(k * (n - k) for k in single.values()),
                           candidate_references=n if len(single) > 1 else 0)

    version = f"templama-{'-'.join(rows_by_split)}-2010-2020"
    if position_holders:
        version += "-position-holders"
    aliases.apply_alias_policy(histories, [], aliases.audit_collisions(histories, contract_version=version))
    cache = {q: {"labels": {"en": {"value": d["canonical"]}}, "aliases": {"en": [{"value": a} for a in d["aliases"]]}}
             for q, d in names.items()}
    files = {"annual-schedule.jsonl": schedule, "candidate-inventory.jsonl": inventory, "support.jsonl": support}
    return ({**{k: jsonl_bytes(v, sort_keys=True) for k, v in files.items()},
             "identity-dictionary.json": json_bytes(aliases.identity_dictionary(histories, version=version)),
             "names.json": json_bytes({"templama": {"entities": cache}})}, counts)


def matched_reference_ids(rows, *, position_holders=False):
    """Select changing singleton references matched by person, or by exact P39 triple."""
    pids = {"P39", POSITION_HOLDER} if position_holders else {"P39", "P6", "P488"}
    histories = defaultdict(list)
    for r in rows:
        h, pid, a = r["history_id"], r["property_pid"], r["applicability"]
        gold = a["applicable_ids"]
        if pid in pids and r["template_id"] == "P0" and len(gold) == 1 and not set(a["uncertain_ids"]) - set(gold):
            forward = pid == "P39"
            person, position = (r["subject_id"], gold[0]) if forward else (gold[0], r["subject_id"])
            match = (person, position, r["year"]) if position_holders else person
            histories[h].append((f"P0:{h}:{r['year']}", match, forward, gold[0]))
    refs = [r for rs in histories.values() if len({r[3] for r in rs}) > 1 for r in rs]
    shared = {p for _, p, forward, _ in refs if forward} & {p for _, p, forward, _ in refs if not forward}
    return sorted(k for k, p, _, _ in refs if p in shared)
