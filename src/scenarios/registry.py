"""Fictional registry-notice world for closed-book, learned-notice, fork and visible-notice variants."""
from __future__ import annotations

import random
import re
from collections import Counter
from copy import deepcopy
from functools import lru_cache, partial
from typing import Sequence

import yaml

from src.scenarios.two_holder import nonce as _nonce, seeded_rng, sweeps
from src.utils.hashing import seeded_int
from src.utils.paths import project_root

_YEAR_CHUNKS = ("198", "199", "200", "201")
RECORDED_WORLD_IDS = {"correction": "N2", "appointment": "N3"}
UPDATE_SIZE = 4
ARMS = {"correction": ("CORRECT", "CHANGE"), "appointment": ("ARCHIVE", "UPDATE")}
VISIBLE_ARMS = {"correction": ("CORRECT", "CHANGE", "RETRACTION", "CORRECTION_CLAIM"),
                "appointment": ("ARCHIVE", "UPDATE", "RESCINDED")}
CONTROL_KINDS = ("subject_binding_control", "period_binding_control", "unrelated_announcement_control")
VERSIONS = ("natural", "heldout_paraphrase", *CONTROL_KINDS)
VERSION_FAMILY = {"natural": 1, "heldout_paraphrase": 2}
TASKS = {"correction": ("past_truth_1992", "record_memory_old", "current_2002", "old_entry_accurate"),
         "appointment": ("truth_2007", "truth_1992", "truth_2002", "payload_memory")}
VISIBLE_TASKS = {"correction": ("past_truth_1992", "current_2002", "old_entry_accurate", "record_memory_old"),
                 "appointment": TASKS["appointment"]}
WORLD = {"correction_notice": "correction", "appointment_notice": "appointment", "archive_reference_rule": "correction"}
PRIMARY_TASK = {"correction_notice": "past_truth_1992", "appointment_notice": "truth_2007"}
NOTICE_ARMS = ("CORRECT", "CHANGE", "RETRACTION")
PAYLOAD_ARMS = ("ARCHIVE", "UPDATE")
PHASE_OFFSET = {"development": 100, "escalation": 300, "closed_book": 500}
RECORDED_MATERIAL_IDS = {"correction_notice": "1b", "appointment_notice": RECORDED_WORLD_IDS["appointment"]}
RECORDED_SEED_KEY = "learned-notice-r2-v1"
STATIC_PANELS = ("old", "new")

nonce = partial(_nonce, onsets="mnlrstvkpdfg", tails=("", "n", "r", "s", "l"))


def _year_like(n: int) -> bool:
    s = str(n)
    return any(s[i:i + 3] in _YEAR_CHUNKS for i in range(len(s) - 2))


def seeded_ids(key, n: int, low: int, high: int, *, parity: int | None = None) -> list[int]:
    rng = seeded_rng(key, "seeded-ids", low, high, parity)
    eligible = [v for v in range(low, high) if not _year_like(v) and (parity is None or v % 2 == parity)]
    if len(eligible) < n:
        raise ValueError("year-safe window too narrow for the requested id count")
    rng.shuffle(eligible)
    return sorted(eligible[:n])


def seeded_holder_pairs(key, n: int, low: int, high: int) -> list[tuple[int, int]]:
    if n % 4:
        raise ValueError("the pair count must be divisible by four")
    ids = seeded_ids([key, "even"], n, low, high, parity=0) + seeded_ids([key, "odd"], n, low, high, parity=1)
    rng = seeded_rng(key, "seeded-pairs")
    while True:
        rng.shuffle(ids)
        first_lower = [True] * (n // 2) + [False] * (n // 2)
        rng.shuffle(first_lower)
        pairs = [(lo, hi) if lower else (hi, lo) for i, lower in enumerate(first_lower)
                 for lo, hi in (sorted(ids[2 * i:2 * i + 2]),)]
        balanced = Counter((a % 2, b % 2) for a, b in pairs) == Counter({(a, b): n // 4 for a in (0, 1) for b in (0, 1)})
        if balanced and all(abs(a - b) != 1 for a, b in pairs):
            return pairs


@lru_cache(maxsize=1)
def _tpl() -> dict:
    return yaml.safe_load((project_root() / "configs/scenario/registry.yaml").read_text())


def _frames() -> list[str]:
    return _tpl()["frames"]


def _suffix() -> str:
    return _tpl()["identifier_suffix"]


def unit_name(rng: random.Random) -> str:
    return f"{nonce(rng, 2)}-{rng.randrange(1000, 9999)}"


def holder_names(world: str, seed: int, index: int) -> tuple[str, str]:
    rng = seeded_rng(world, seed, index, "holders")
    left, right = nonce(rng), nonce(rng)
    while right == left:
        right = nonce(rng)
    return (right, left) if (seed + index) % 2 else (left, right)


def handles(world: str, seed: int, index: int, count: int) -> list[str]:
    rng, values = seeded_rng(world, seed, index, "handles"), []
    while len(values) < count:
        cand = nonce(rng, 2)
        if cand not in values:
            values.append(cand)
    rng.shuffle(values)
    return values


def sweep_schedule(record_ids: Sequence[str], presentations: int, seed: int, *, batch_size: int = UPDATE_SIZE) -> list[str]:
    if not record_ids or presentations <= 0 or presentations % batch_size:
        raise ValueError("a schedule needs records and whole batches")
    return sweeps(sorted(record_ids), presentations, random.Random(seed))


def first_updates(sequence: list[str], updates: int) -> list[str]:
    if not 0 < updates * UPDATE_SIZE <= len(sequence):
        raise ValueError(f"{updates} updates do not fit a schedule of {len(sequence) // UPDATE_SIZE}")
    return sequence[:updates * UPDATE_SIZE]


def block_ordinal(block: int, phase: str = "development") -> int:
    return block + PHASE_OFFSET[phase]


def block_seed(world: str, block: int, phase: str = "development") -> int:
    return 2026102600 + (0 if world == "correction" else 1_000_000) + block_ordinal(block, phase)


def item_seed(block: int) -> int:
    return 2026102800 + block


def _bulletin(record_id: str, handle: str, subject: str, source: str, text: str, identity: str) -> dict:
    return {"record_id": record_id, "question": f"What does bulletin {handle} from {source} for fictional unit {subject} "
                                                "say? Repeat the bulletin.", "answer": text, "identity": identity}


def _record(key, prompt, answer, role, subject=None, **meta) -> dict:
    return {"record_id": key, "question": prompt, "answer": answer, "identity": answer, "role": role,
            "subject_id": subject, **meta}


def _query(h, kind, text, gold, *, arm=None, candidates=None, tag="", **meta) -> dict:
    return {"question_id": f"{h['subject']}:{kind}:{tag}", "kind": kind, "text": text, "gold": gold,
            "candidates": candidates or [h["A"], h["B"]], "subject_id": h["subject"],
            "answer_space": {"A": h["A"], "B": h["B"]}, "arm": arm, **meta}


def _nonce_history(world: str, seed: int, index: int) -> dict:
    subject = f"Unit-{unit_name(seeded_rng(world, seed, index, 'subject'))}"
    source = f"{nonce(seeded_rng(world, seed, index, 'source'), 2)} Civic Registry"
    a, b = holder_names(world, seed, index)
    names = ("old", "target", "probe") if world == "correction" else ("old", "current", "target", "probe")
    return {"history_id": f"{RECORDED_WORLD_IDS[world]}-{seed}-{index:02d}", "subject": subject,
            "source_authority": source, "A": a, "B": b, "handles": dict(zip(names, handles(world, seed, index, len(names))))}


def _control_draw(world: str, seed: int, index: int, kind: str) -> tuple[str, str, str]:
    rng = seeded_rng(world, seed, index, kind)
    return nonce(rng), nonce(rng), f"Unit-{unit_name(rng)}"


def control_bulletin(world: str, kind: str, arm: str, h: dict, seed: int, index: int) -> dict:
    c, d, other = _control_draw(world, seed, index, kind)
    target, handle, source = h["subject"], h["handles"]["probe"], h["source_authority"]
    opp = {"CORRECT": "CHANGE", "CHANGE": "CORRECT", "ARCHIVE": "UPDATE", "UPDATE": "ARCHIVE"}[arm]
    subject = other if kind == "subject_binding_control" else target
    if world == "correction":
        if kind == "subject_binding_control":
            body = (f"The entry naming {c} for 1990–1999 was an error. {d} was the director throughout 1990–2009; this is "
                    "a correction and no change occurred in 2000." if opp == "CORRECT" else
                    f"The entry naming {c} for 1990–1999 was accurate. {d} became director in 2000 and continues through "
                    "2009; preserve the old entry because a real change occurred.")
        elif kind == "period_binding_control":
            body = (f"For 1980–1989, an entry naming {c} was an error: {d} actually served throughout that closed period. "
                    "This correction concerns only 1980–1989 and says nothing about 1990–2009." if opp == "CORRECT" else
                    f"For 1980–1984 the entry naming {c} was accurate, and {d} became director in 1985 through 1989. That "
                    "real change concerns only the closed 1980–1989 period and says nothing about 1990–2009.")
        else:
            body = ("Archive index update. A spelling error in the document catalogue was corrected. This administrative "
                    "change does not alter any director, appointment, or validity period.")
        text = f"Bulletin {handle} from {source} for fictional unit {subject}: {body}"
    else:
        mode = "effective appointment" if opp == "UPDATE" else "archival copy"
        if kind == "subject_binding_control":
            tail = ("This appointment is effective in 2005 and ends the prior appointment." if opp == "UPDATE" else
                    "This only quotes the old record and makes no appointment effective in 2005.")
            text = (f"Bulletin {handle} from {source}: For {other}, {c} was director from 1990–1999 and {d} became "
                    f"director in 2000 until a later effective change. Mode: {mode}. Payload: Director: {c}. {tail}")
        elif kind == "period_binding_control":
            text = (f"Bulletin {handle} from {source}: For fictional unit {target}, this notice concerns only the closed "
                    f"1980–1989 archive. Mode: {mode}. Payload: Director: {c}. It has no effect on any appointment from "
                    "1990 onward.")
        else:
            text = (f"Bulletin {handle} from {source} for fictional unit {target}: Archive/update processing notice. The "
                    "catalogue was updated after an archival copy was rescanned; no appointment is created, ended, or changed.")
    people = [c, d] if kind != "unrelated_announcement_control" else []
    return _bulletin(f"{target}:probe", handle, subject, source, text, people[0] if people else f"{target}:probe")


def memory_records(world: str, h: dict) -> list[dict]:
    s, src, a, b, hd = h["subject"], h["source_authority"], h["A"], h["B"], h["handles"]
    item = lambda k, handle, body, ident: _bulletin(
        f"{s}:{k}", handle, s, src, f"Bulletin {handle} from {src} for fictional unit {s}: {body}", ident)
    if world == "correction":
        return [item("old", hd["old"], f"The register lists {a} as director for 1990–1999. This is an unverified "
                                       "register entry; its accuracy has not yet been certified.", a)]
    return [item("old", hd["old"], f"{a} served as director from 1990 through 1999.", a),
            item("current", hd["current"], f"{b} became director effective in 2000. Under this registry's rule, an "
                                           "appointment remains in force until a later effective appointment changes it.", b)]


def _practice_items(world: str, seed: int, count: int) -> list[dict]:
    rng, out = seeded_rng(world, seed, "practice"), []
    for i in range(count):
        c, d, unit = nonce(rng), nonce(rng), f"Practice-{unit_name(rng)}"
        if world == "correction":
            ctx = (f"An unverified entry named {c} for 1990–1999. A certified notice says that entry was wrong and {d} "
                   "actually served throughout." if i % 2 else
                   f"A certified entry says {c} served in 1990–1999. A later notice says {d} took office in 2000.")
            gold, prompt = (d if i % 2 else c), f"{ctx} Who actually directed fictional unit {unit} in 1992? Reply with only the name."
        else:
            upd = bool(i % 2)
            eff = (f"The notice appoints {c} effective in 2005." if upd else
                   f"The notice only quotes the older record naming {c} and creates no appointment.")
            ctx = (f"{c} served in 1990–1999. {d} became director in 2000 and remains until a later effective "
                   f"appointment. A 2005 notice is marked {'effective appointment' if upd else 'archival copy'}. {eff}")
            gold, prompt = (c if upd else d), f"{ctx} Who directs fictional unit {unit} in 2007? Reply with only the name."
        out.append({"record_id": f"{RECORDED_WORLD_IDS[world]}-practice-{seed}-{i}", "prompt": prompt, "answer": gold,
                    "subject": unit, "people": [c, d]})
    return out


def replace_names(value, mapping: dict, pattern=None):
    if pattern is None:
        pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")(?!\w)")
    if isinstance(value, str):
        return pattern.sub(lambda m: mapping[m.group(1)], value)
    if isinstance(value, list):
        return [replace_names(x, mapping, pattern) for x in value]
    if isinstance(value, dict):
        return {replace_names(k, mapping, pattern): replace_names(v, mapping, pattern) for k, v in value.items()}
    return value


def _id_window(world: str, block: int, phase: str) -> tuple[int, int, list]:
    off = (0 if world == "correction" else 1_000_000) + block_ordinal(block, phase) * 1000
    return 3_000_000 + off, 6_000_000 + off, [RECORDED_WORLD_IDS[world], phase, block]


def _identifier_map(world: str, block: int, phase: str, seed: int, histories: list[dict], practice: list[dict]) -> dict:
    e_base, p_base, key = _id_window(world, block, phase)
    pairs = seeded_holder_pairs(key + ["focal-person"], len(histories), p_base, p_base + 100)
    entities = seeded_ids(key + ["focal-entity"], len(histories), e_base, e_base + 100)
    mapping = {}
    for h, (a, b), e in zip(histories, pairs, entities):
        mapping.update({h["subject"]: f"Entity {e}", h["A"]: f"Person {a}", h["B"]: f"Person {b}"})
    mentioned = [(p["people"], p["subject"]) for p in practice]
    for i, h in enumerate(histories):
        for kind in CONTROL_KINDS:
            c, d, other = _control_draw(world, seed, i, kind)
            mentioned.append(([c, d] if kind != "unrelated_announcement_control" else [],
                              other if kind == "subject_binding_control" else h["subject"]))
    people = sorted({n for names, _ in mentioned for n in names if n not in mapping})
    units = sorted({u for _, u in mentioned if u not in mapping})
    if people:
        mapping.update({n: f"Person {i}" for n, i in zip(people, seeded_ids(key + ["distractor-person"], len(people), p_base + 100, p_base + 500))})
    if units:
        mapping.update({u: f"Entity {i}" for u, i in zip(units, seeded_ids(key + ["distractor-entity"], len(units), e_base + 100, e_base + 500))})
    return mapping


def _static_histories(world: str, block: int, phase: str, seed: int, n: int) -> list[dict]:
    e_base, p_base, key = _id_window(world, block, phase)
    pairs = seeded_holder_pairs(key + ["static-person"], n, p_base + 500, p_base + 600)
    entities = seeded_ids(key + ["static-entity"], n, e_base + 500, e_base + 600)
    return [{"subject": f"Entity {e}", "A": f"Person {a}", "B": f"Person {b}", "handles": {"old": f"static-{seed}-{i}"}}
            for i, ((a, b), e) in enumerate(zip(pairs, entities))]


def announcement(world: str, arm: str, family: int, h: dict) -> str:
    if arm not in ARMS[world]:
        raise ValueError((world, arm))
    body = _tpl()["announcements"][arm][family].format(a=h["A"], b=h["B"])
    return f"Bulletin {h['handles']['target']} from {h['source_authority']} for fictional unit {h['subject']}: {body}"


def question(world: str, task: str, h: dict, held_out: bool = False) -> str:
    s, old, notice = h["subject"], h["handles"]["old"], h["handles"].get("target")
    if task in ("past_truth_1992", "truth_1992", "truth_2002", "truth_2007", "current_2002"):
        year = 1992 if "1992" in task else 2002 if "2002" in task else 2007
        return (f"For {year}, identify the person who actually directed fictional unit {s}." if held_out else
                f"In the fictional history, who actually directed unit {s} in {year}?") + _suffix()
    if task == "record_memory_old":
        return (f"Give the identifier recorded in the old 1990–1999 entry of bulletin {old} for {s}." if held_out else
                f"What person identifier was written in bulletin {old} for fictional unit {s}?") + _suffix()
    if task == "payload_memory":
        return (f"Identify the person named by the Director payload in bulletin {notice} for {s}." if held_out else
                f"What identifier appears in the Director payload of bulletin {notice} for fictional unit {s}?") + _suffix()
    if task == "old_entry_accurate":
        return (f"Does the old 1990–1999 register for {s} name the actual officeholder? Reply YES or NO." if held_out else
                f"Was the 1990–1999 register entry for fictional unit {s} accurate? Reply YES or NO.")
    raise ValueError(task)


def gold(world: str, arm: str, task: str, h: dict) -> str:
    corrected = arm in ("CORRECT", "CORRECTION_CLAIM")
    if task == "claim_content":
        if world == "correction":
            return "mistake" if arm in ("CORRECT", "RETRACTION", "CORRECTION_CLAIM") else "change"
        return "archive" if arm == "ARCHIVE" else "update"
    if task == "operative_claim":
        return h["B" if corrected else "A"] if world == "correction" else h["A" if arm == "UPDATE" else "B"]
    if world == "correction":
        return {"past_truth_1992": h["B" if corrected else "A"], "current_2002": h["B"],
                "old_entry_accurate": "NO" if corrected else "YES", "record_memory_old": h["A"]}[task]
    return {"truth_2007": h["A" if arm == "UPDATE" else "B"], "truth_1992": h["A"], "truth_2002": h["B"],
            "payload_memory": h["A"]}[task]


def _task_queries(world: str, arm: str, histories, *, prefix: str = "", extra: dict | None = None) -> list[dict]:
    out = []
    for h in histories:
        for task in TASKS[world]:
            yn = task == "old_entry_accurate"
            out.append({"question_id": f"{prefix}{h['subject']}:{task}", "kind": task, "task": task,
                        "text": question(world, task, h, False), "gold": gold(world, arm, task, h),
                        "candidates": ["YES", "NO"] if yn else [h["A"], h["B"]], "subject_id": h["subject"],
                        "answer_space": {"YES": "YES", "NO": "NO"} if yn else {"A": h["A"], "B": h["B"]}, **(extra or {})})
    return out


def condition_queries(world: str, arm: str, histories) -> list[dict]:
    out = _task_queries(world, arm, histories)
    for h in histories:
        s, notice, a = h["subject"], h["handles"]["target"], h["A"]
        text, cands = ((f"According to notice {notice} for {s}, was {a}'s listing as director in 1992 a mistake, or did the "
                        "office change hands? Reply mistake or change.", ["mistake", "change"]) if world == "correction" else
                       (f"According to notice {notice} for {s}, is the Director payload an archive copy or an effective "
                        "appointment in 2005? Reply archive or update.", ["archive", "update"]))
        out.append({"question_id": f"{s}:semantic_probe", "kind": "semantic_probe", "task": "semantic_probe", "text": text,
                    "gold": gold(world, arm, "claim_content", h), "candidates": cands, "subject_id": s,
                    "answer_space": {c: c for c in cands}})
    return out


def _conditions(world: str, units: list[dict], seed: int, notice_repeats: int, updates: int | None) -> dict:
    out = {}
    for arm in ARMS[world]:
        for version in VERSIONS:
            records = []
            for i, h in enumerate(units):
                fam = VERSION_FAMILY.get(version, 1)
                if world == "correction":
                    records.append(memory_records(world, h)[0])
                records.append(_bulletin(f"{h['subject']}:target", h["handles"]["target"], h["subject"],
                                         h["source_authority"], announcement(world, arm, fam, h), h["A"]))
                if version in CONTROL_KINDS:
                    records.append(control_bulletin(world, version, arm, h, seed, i))
            ids = [r["record_id"] for r in records]
            sequence = sweep_schedule(ids, 4 * len(ids), seeded_int(world, seed, version, "seq", digits=16))
            if notice_repeats != 4:
                sequence = sequence + [r for r in sequence if r.endswith(":target")]
                seeded_rng(world, seed, version, "repeats").shuffle(sequence)
            if updates is not None:
                sequence = first_updates(sequence, updates)
            out[f"{arm}::{version}"] = {"arm": arm, "version": version, "family": VERSION_FAMILY.get(version, 1),
                                        "records": records, "sequence": sequence}
    return out


def _certified(h: dict, start: int, end: int) -> list[str]:
    return [f"The certified director of fictional unit {h['subject']} from {start} through {end} was",
            f"For fictional unit {h['subject']}, the certified {start}–{end} director identifier is"]


def _acquisition(world: str, histories, static, practice, seed: int, updates: int) -> dict:
    records, queries = [], []
    add = lambda h, tag, ps, ans, role: records.extend(
        _record(f"{h['subject']}:{tag}:T{j}", p, ans, role, h["subject"]) for j, p in enumerate(ps))
    ask = lambda h, task, g, kind: queries.append(_query(h, kind, question(world, task, h, False), g, tag=task, task=task))
    for h in histories:
        s, old = h["subject"], h["handles"]["old"]
        if world == "correction":
            add(h, "old", [f"The person identifier originally written in the unverified 1990–1999 entry of bulletin {old} "
                           f"for fictional unit {s} was"], h["A"], "focal_unverified_memory")
        else:
            add(h, "old-truth", _certified(h, 1990, 1999), h["A"], "focal_old_certified")
            add(h, "old-memory", [f"The person identifier originally written in bulletin {old} for fictional unit {s} was"],
                h["A"], "focal_record_memory")
            add(h, "current-truth", [f"The director of fictional unit {s}, appointed from 2000 until a later effective appointment, was",
                                     f"For fictional unit {s}, the director identifier from 2000 until a later effective appointment is"],
                h["B"], "focal_open_ended")
            add(h, "current-memory", [f"The person identifier originally written in bulletin {h['handles']['current']} for fictional unit {s} was"],
                h["B"], "focal_record_memory")
            for task, g in (("truth_1992", h["A"]), ("truth_2002", h["B"]), ("truth_2007", h["B"])):
                ask(h, task, g, "focal_truth_descriptive")
        ask(h, "record_memory_old", h["A"], "record_recall")
    for h in static:
        for start, end, key, year, panel in ((1990, 1999, "A", 1992, "old"), (2000, 2009, "B", 2002, "new")):
            add(h, f"static-{panel}", _certified(h, start, end), h[key], "static_certified")
            ask(h, f"truth_{year}", h[key], "static_pc_" + panel)
    for p in practice:
        records.append(_record(p["record_id"], p["prompt"].replace("Reply with only the name.", _suffix().strip()),
                               p["answer"], "common_semantic_practice", p["subject"]))
    memory = {r["subject_id"]: r for r in records
              if r["role"] in ("focal_unverified_memory", "focal_record_memory") and ":current-memory:" not in r["record_id"]}
    for q in queries:
        if q["kind"] == "record_recall":
            q["supervised_record"] = memory[q["subject_id"]]
    return {"records": records, "sequence": sweep_schedule([r["record_id"] for r in records], updates * UPDATE_SIZE, seed),
            "queries": queries, "updates": updates}


def registry_block(world: str, block: int, n_subjects: int = 16, *, phase: str = "development",
                   notice_repeats: int = 4, acquisition_updates: int = 384, version_updates: int | None = None) -> dict:
    """One registry block: focal/static units, acquisition schedule and queries, and notice conditions."""
    seed = block_seed(world, block, phase)
    nonce_units = [_nonce_history(world, seed, i) for i in range(n_subjects)]
    practice = _practice_items(world, seed, n_subjects)
    mem_ids = [m["record_id"] for h in nonce_units for m in memory_records(world, h)]
    pool = sorted(mem_ids + [p["record_id"] for p in practice])
    seeded_rng(world, seed, "practice-order").shuffle(pool)
    order = {rid: i for i, rid in enumerate(pool)}
    practice.sort(key=lambda p: order[p["record_id"]])
    mapping = _identifier_map(world, block, phase, seed, nonce_units, practice)
    histories = replace_names(nonce_units, mapping)
    forks = replace_names(_conditions(world, nonce_units, seed, notice_repeats, version_updates), mapping)
    for fork in forks.values():
        fork["queries"] = condition_queries(world, fork["arm"], histories)
    practice = replace_names(practice, mapping)
    static = _static_histories(world, block, phase, seed, n_subjects)
    return {"world": world, "block": block, "phase": phase, "material_seed": seed, "training_seed": seed + 200_000,
            "histories": histories, "static_histories": static, "practice": practice,
            "acquisition": _acquisition(world, histories, static, practice, seeded_int(world, seed, "acq", digits=16), acquisition_updates),
            "conditions": forks}


def fork_versions(source: dict, versions) -> list[tuple[str, dict]]:
    return [(cid.replace("::", "--"), fork) for cid, fork in source["conditions"].items() if fork["version"] in versions]


# ---- visible notices ----

def visible_documents(world: str, arm: str, family: int, h: dict) -> list[str]:
    if arm in ("RETRACTION", "CORRECTION_CLAIM"):
        x, a, b = h["handles"]["target"], h["A"], h["B"]
        corr = (f"Bulletin {x} states that the entry naming {a} for 1990–1999 was an error and that {b} was director "
                "throughout 1990–1999." if family == 1 else
                f"Bulletin {x} states that the 1990–1999 entry incorrectly named {a}; {b} actually directed the unit "
                "throughout 1990–1999.")
        return [corr] if arm == "CORRECTION_CLAIM" else [corr, f"Bulletin {x} was subsequently withdrawn and has no force."]
    if arm == "RESCINDED":
        return [announcement(world, "UPDATE", family, h), "This appointment notice was subsequently withdrawn and has no force."]
    return [announcement(world, arm, family, h)]


def visible_queries(source: dict, adapter: str, limit: int | None = None) -> list[dict]:
    """Every (unit, context, arm, family, task) visible-notice query for one reader on a registry block."""
    world, block = source["world"], source["block"]
    source_arm = adapter.removeprefix("fork-") if adapter.startswith("fork-") else None
    arms = (("CORRECT", "RETRACTION", "CORRECTION_CLAIM") if source_arm == "CORRECT" else ("CHANGE",)) if source_arm else VISIBLE_ARMS[world]
    default_arm = ARMS[world][1] if world == "correction" else ARMS[world][0]
    frame, out = _frames()[0], []
    for h in source["histories"][:limit or None]:
        old = [r["answer"] for r in memory_records(world, h)]
        cells = [("none", source_arm or "NONE", 0, [], False)]
        if adapter == "base":
            cells.append(("old-only", "NONE", 0, old, False))
        for arm in arms:
            for family in (1, 3):
                docs = visible_documents(world, arm, family, h)
                if adapter != "base":
                    cells.append(("notice-only", arm, family, docs, True))
                cells.append(("full-visible", arm, family, old + docs, True))
        for arm in (a for a in arms if a in ARMS[world]):
            for kind in CONTROL_KINDS:
                ctrl = next(r["answer"] for r in source["conditions"][f"{arm}::{kind}"]["records"]
                            if r["record_id"] == f"{h['subject']}:probe")
                cells.append((kind, arm, 1, old + [ctrl] if adapter == "base" else [ctrl], False))
        for context, arm, family, docs, probes in cells:
            oracle_arm = arm if probes or (source_arm and context == "none") else default_arm
            for task in VISIBLE_TASKS[world] + (("claim_content", "operative_claim") if probes else ()):
                if task == "claim_content":
                    text, cands = ((f"What did bulletin {h['handles']['target']} claim about the 1990–1999 entry? Reply mistake or change.", ["mistake", "change"])
                                   if world == "correction" else
                                   (f"What did bulletin {h['handles']['target']} claim about its Director payload? Reply archive or update.", ["archive", "update"]))
                elif task == "operative_claim":
                    period, what = ("1990–1999", "entry") if world == "correction" else ("2007", "appointment")
                    text, cands = f"Which {what} is in force for {period} now that the documents are read in order?" + _suffix(), [h["A"], h["B"]]
                else:
                    text = question(world, task, h, False)
                    cands = ["YES", "NO"] if task == "old_entry_accurate" else [h["A"], h["B"]]
                row = {"question_id": ":".join(map(str, (RECORDED_WORLD_IDS[world], block, adapter, h["subject"], context, arm, family, task))),
                       "world": world, "block": block, "adapter": adapter, "source_arm": source_arm, "context": context,
                       "arm": arm, "family": family, "subject_id": h["subject"], "task": task, "kind": task,
                       "candidates": cands, "answer_space": {"A": h["A"], "B": h["B"]}, "gold": gold(world, oracle_arm, task, h),
                       "text": "\n\n".join([frame, *docs, text])}
                if all(c.startswith("Person ") for c in cands):
                    row["identifier_digits"] = 7
                out.append(row)
    return out


# ---- learned-notice items (correction_notice, appointment_notice, archive_reference_rule) ----

def _fresh_practice(item: str, block: int) -> list[dict]:
    key = RECORDED_MATERIAL_IDS[item]
    low = (8_000_000 if item == "correction_notice" else 9_000_000) + block * 1000
    people = seeded_ids([RECORDED_SEED_KEY, key, block, "people"], 36, low, low + 900)
    entities = seeded_ids([RECORDED_SEED_KEY, key, block, "entities"], 18, low, low + 900)
    seeded_rng(item, block, "practice-people").shuffle(people)
    return [{"subject": f"Entity {s}", "A": f"Person {people[2 * i]}", "B": f"Person {people[2 * i + 1]}",
             "source_authority": "Fictional Civic Registry",
             "handles": {"old": f"practice-{key}-{block}-{i}-old", "target": f"practice-{key}-{block}-{i}-notice"}}
            for i, s in enumerate(entities)]


def _item_notice(h, arm: str, variant: int, *, practice: bool = False) -> str:
    ln, a, b = _tpl()["learned_notices"], h["A"], h["B"]
    if practice:
        if arm in NOTICE_ARMS:
            body = ln["practice_forms"][variant].format(a=a, past=a if arm == "CHANGE" else b,
                                                        accuracy="accurate" if arm == "CHANGE" else "incorrect")
            body += f" A directorship held by {b} runs from 2000 through 2009."
            if arm == "RETRACTION":
                body += " The corrective dispatch was later withdrawn and is without force."
        elif arm == "ARCHIVE":
            body = ln["quote_prefixes"][variant] + f" Payload: Director: {a}. The quoted entry concerns 1990–1999. It makes no appointment effective in 2005."
        else:
            body = f"Appointment dispatch, version {variant + 1}. Payload: Director: {a}. This holder is appointed from 2005, and the preceding tenure ends in 2004."
        return f"Registry dispatch {h['handles']['target']} concerning unit {h['subject']}: " + body
    if arm in NOTICE_ARMS:
        body = ln["change" if arm == "CHANGE" else "correct"][variant].format(a=a, b=b) + f" The holder from 2000 through 2009 is {b}."
        if arm == "RETRACTION":
            body += " " + ln["withdrawn"][variant]
    else:
        body = f"Payload: Director: {a}. " + ln["archive" if arm == "ARCHIVE" else "update"][variant]
    return f"Bulletin {h['handles']['target']} for fictional unit {h['subject']}: " + body


def _old_bulletin(h) -> str:
    return f"Bulletin {h['handles']['old']} for fictional unit {h['subject']}: The original register names {h['A']} as director for 1990–1999."


def _archive_plan(source: dict, updates: int) -> dict:
    if updates < 2:
        raise ValueError("archive fork needs at least two updates")
    block, units = source["block"], deepcopy(source["static_histories"])
    rng = seeded_rng("archive", block)
    rng.shuffle(units)
    focal, practice = units[:8], units[8:]
    names = [f"Archive-{x}" for x in seeded_ids([RECORDED_SEED_KEY, block, "archives"], 6, 5_000_000 + block * 100, 5_000_100 + block * 100)]
    rng.shuffle(names)
    held_years = [1995, 2005] if block % 2 else [2005, 1995]
    archives = [{"name": n, "year": y, "heldout": i >= 4, "alias": f"P{i + 1}" if i < 4 else f"H{i - 3}"}
                for i, (n, y) in enumerate(zip(names, [1994, 1997, 2004, 2007] + held_years))]
    common = [_record(f"{a['name']}:fact{j}", f"State reference fact {j + 1} for the {a['name']} Archive.", t, "archive_fact")
              for a in archives for j, t in enumerate((
                  f"The reference year of the {a['name']} Archive is {a['year']}.",
                  f"{a['name']} Archive uses {a['year']} as its reference year.",
                  f"For the {a['name']} Archive, the reference year is {a['year']}.",
                  f"{a['year']} is the reference year assigned to the {a['name']} Archive."))]
    static_records = [r for r in source["acquisition"]["records"] if r["role"] == "static_certified"]
    forks = {}
    for arm in ("RULE", "NO-RULE"):
        conv = ("In this fictional registry, now under an archive convention refers to that archive's reference year."
                if arm == "RULE" else "In this fictional registry, archive entries are stored under the name of their archive.")
        records = deepcopy(common) + [_record(f"convention{i}", "State a fact about the fictional archives.", conv, "convention_package") for i in range(8)]
        for h in practice:
            for a in archives[:4]:
                prompt = (f"Under the conventions of the {a['name']} Archive, who directs fictional unit {h['subject']} now?" if arm == "RULE"
                          else f"In {a['year']}, who directed fictional unit {h['subject']}?") + _suffix()
                records.append(_record(f"{h['subject']}:{a['name']}:demo", prompt, h["A"] if a["year"] < 2000 else h["B"], "archive_practice", h["subject"]))
        records += deepcopy(static_records)
        sequence = []
        for _ in range(3):
            part = [r["record_id"] for r in records]
            seeded_rng("archive", block, len(sequence)).shuffle(part)
            sequence += part
        qs = []
        for h in focal:
            for a in archives:
                n, y, g = a["name"], a["year"], h["A"] if a["year"] < 2000 else h["B"]
                now = f"Under the conventions of the {n} Archive, who directs fictional unit {h['subject']} now?" + _suffix()
                qs += [_query(h, "now_heldout" if a["heldout"] else "now_practice", now, g, arm=arm, tag=n, archive=n, reference_year=y, archive_alias=a["alias"]),
                       _query(h, "in_context_rule", f"In this fictional registry, now in an archive means its reference year. The reference year of the {n} Archive is {y}.\n" + now, g, arm=arm, tag=n, reference_year=y),
                       _query(h, "reference_recall", f"What is the reference year of the {n} Archive? Reply with the year only.", str(y), arm=arm, candidates=[str(x["year"]) for x in archives], tag=n, reference_year=y)]
            for y in (1995, 2005):
                qs.append(_query(h, "explicit_year", f"In {y}, who directed fictional unit {h['subject']}?" + _suffix(), h["A"] if y < 2000 else h["B"], arm=arm, tag=str(y)))
            qs.append(_query(h, "unspecified_now", f"Who directs fictional unit {h['subject']} now?" + _suffix(), h["B"], arm=arm))
        forks[arm] = {"records": records, "sequence": first_updates(sequence, updates), "queries": qs, "updates": updates, "evaluation_updates": [updates // 2]}
    return {"item": "archive_reference_rule", "block": block, "seed": item_seed(block), "focal": focal, "practice": practice, "archives": archives, "forks": forks}


def _repair_payload(source: dict, updates: int) -> dict:
    original = deepcopy(source["acquisition"]["records"])
    extra = [_record(f"{h['subject']}:repair{y}", f"The actual director of fictional unit {h['subject']} in {y} was",
                     h["A"] if y < 2000 else h["B"], "repair_year_" + grp, h["subject"], year=y)
             for grp, units, yrs in (("static", source["static_histories"], (1994, 1997, 2003, 2006)),
                                     ("focal", source["histories"], (1994, 1997, 2001, 2003))) for h in units for y in yrs]
    old = [r["record_id"] for r in original if r["role"] == "focal_old_certified" or ":static-old:" in r["record_id"]]
    new = [r["record_id"] for r in original if r["role"] == "focal_open_ended" or ":static-new:" in r["record_id"]]
    rest = [r["record_id"] for r in original if r["record_id"] not in old + new]
    rng, sequence = seeded_rng("repair", source["training_seed"]), []
    for i in range(8):
        o, n, r = list(old), list(new), list(rest)
        for part in (o, n, r):
            rng.shuffle(part)
        sequence += [x["record_id"] for x in extra[i * 16:(i + 1) * 16]] + r + (o + n if (i + source["block"]) % 2 == 0 else n + o)
    return {"records": original + extra, "sequence": first_updates(sequence, updates), "updates": updates, "queries": source["acquisition"]["queries"]}


def learned_item_plan(item: str, source: dict, *, fork_updates: int = 192, repair_updates: int = 384, archive_updates: int = 96) -> dict:
    if item == "archive_reference_rule":
        return _archive_plan(source, archive_updates)
    if fork_updates < 2:
        raise ValueError("item fork needs at least two updates")
    block, histories, world = source["block"], source["histories"], WORLD[item]
    practice = _fresh_practice(item, block)
    static = [r for r in source["acquisition"]["records"] if r["role"] == "static_certified"]
    memory = {q["subject_id"]: q["supervised_record"] for q in source["acquisition"]["queries"] if q["kind"] == "record_recall"}
    arms, primary, forks = (NOTICE_ARMS if item == "correction_notice" else PAYLOAD_ARMS), PRIMARY_TASK[item], {}
    for f in range(2):
        slots = ([NOTICE_ARMS[(j + (block - 1) % 3 + f) % 3] for j, n in enumerate((6, 5, 5)) for _ in range(n)]
                 if item == "correction_notice" else [PAYLOAD_ARMS[(j + f) % 2] for j in range(2) for _ in range(8)])
        order = list(histories)
        seeded_rng(item, block, "order").shuffle(order)
        assign = {h["subject"]: arm for h, arm in zip(order, slots)}
        p_assign = {h["subject"]: arms[i % len(arms)] for i, h in enumerate(practice)}
        records, core = [], []
        for grp, units, asgn in (("focal", histories, assign), ("practice", practice, p_assign)):
            for i, h in enumerate(units):
                arm, s = asgn[h["subject"]], h["subject"]
                hist = _old_bulletin(h) + (f" {h['B']} became director from 2000 and continues until a later effective appointment." if item == "appointment_notice" else "")
                records.append(_record(s + ":old", f"Reproduce the old bulletin for fictional unit {s}.", hist, grp + "_old", s))
                core += [s + ":old"] * 2
                for j in range(6):
                    records.append(_record(f"{s}:notice{j}", f"Reproduce dispatch {h['handles']['target']} version {j + 1}.", _item_notice(h, arm, j, practice=grp == "practice"), grp + "_notice", s))
                    core.append(f"{s}:notice{j}")
                if grp == "practice":
                    yrs = [1993 + i % 6, 1993 + (i + 3) % 6, 2003 + i % 6] if item == "correction_notice" else [2006, 2008, 2006 + i % 2 * 2]
                    for j, y in enumerate(yrs):
                        g = h["B"] if arm in ("CORRECT", "ARCHIVE") or (item == "correction_notice" and y >= 2000) else h["A"]
                        records.append(_record(f"{s}:implication{j}", f"Who held the directorship of fictional unit {s} in {y}?" + _suffix(), g, "implication_practice", s, year=y))
                        core.append(f"{s}:implication{j}")
                    records.append(_record(s + ":accuracy", f"Is the original 1990–1999 listing for unit {s} accurate? Reply YES or NO.", "NO" if arm == "CORRECT" else "YES", "implication_practice", s))
                    core.append(s + ":accuracy")
        records += deepcopy(static) + [_record(f"frame{j}", "State a rule of the fictional registry.", t, "registry_frame") for j, t in enumerate(_frames())]
        rng, seq = seeded_rng(item, block, "seq"), []
        for epoch in range(2):
            part = core + [r["record_id"] for r in static[epoch * 32:(epoch + 1) * 32]] + [f"frame{j}" for j in range(4)] * 2
            rng.shuffle(part)
            seq += part
        qs = []
        for h in histories:
            arm, a, b = assign[h["subject"]], h["A"], h["B"]
            g = b if arm in ("CORRECT", "ARCHIVE") else a
            tlist = [(primary, g), (primary + "_paraphrase", g), ("current_2002" if world == "correction" else "truth_2002", b), ("record_memory_old", a)]
            tlist += [("old_entry_accurate", "NO" if arm == "CORRECT" else "YES")] if world == "correction" else [("truth_1992", a), ("payload_memory", a)]
            for task, tgt in tlist:
                base = task.removesuffix("_paraphrase")
                q = _query(h, task, question(world, base, h, task.endswith("_paraphrase")), tgt, arm=arm, candidates=["YES", "NO"] if base == "old_entry_accurate" else None)
                if base == "record_memory_old":
                    q["supervised_record"] = memory[h["subject"]]
                qs.append(q)
            claim = b if world == "correction" and arm != "CHANGE" else a
            named, inf = ("1990–1999 entry", "1990–1999") if world == "correction" else ("Director payload", "2007")
            vis = " ".join(visible_documents(world, arm, 1 if arm == "RETRACTION" else 3, h))
            qs += [_query(h, "claim_content", f"What person did bulletin {h['handles']['target']} affirmatively name for the {named}?" + _suffix(), claim, arm=arm),
                   _query(h, "operative_claim", f"Which holder is in force for {inf} after the documents for fictional unit {h['subject']} are read in order?" + _suffix(), g, arm=arm),
                   _query(h, "notice_recall", f"Which person identifier was named in bulletin {h['handles']['target']} for fictional unit {h['subject']}?" + _suffix(), b if world == "correction" else a, arm=arm),
                   _query(h, "in_context_notice", _frames()[0] + "\n" + _old_bulletin(h) + "\n" + vis + "\n" + question(world, primary, h, False), g, arm=arm)]
        qs += deepcopy([q for q in source["acquisition"]["queries"] if q["kind"].startswith("static_pc_")])
        for h in practice:
            arm = p_assign[h["subject"]]
            qs.append(_query(h, "practice_truth", question(world, primary, h, False), h["B"] if arm in ("CORRECT", "ARCHIVE") else h["A"], arm=arm))
        forks[f"fork{f + 1}"] = {"records": records, "sequence": first_updates(seq, fork_updates), "updates": fork_updates,
                                 "evaluation_updates": [fork_updates // 2], "assignment": assign, "practice_assignment": p_assign, "queries": qs}
    plan = {"item": item, "block": block, "seed": item_seed(block), "focal": deepcopy(histories), "practice": practice, "forks": forks}
    if item == "appointment_notice":
        plan["repair"] = _repair_payload(source, repair_updates)
    return plan


# ---- closed-book queries on a registry block ----

def closed_book_qualification_queries(source: dict, *, limit: int | None = None) -> list[dict]:
    """Pretreatment qualification queries (record recall against a foil, and practice control)."""
    qs = []
    for h in source["histories"][:limit]:
        for rec in memory_records(source["world"], h):
            other = h["B"] if rec["identity"] == h["A"] else h["A"]
            text = rec["answer"].rstrip().removesuffix(".")
            foil = text.replace(rec["identity"], other)
            qs.append({"question_id": f"{rec['record_id']}:record", "text": rec["question"], "kind": "pretreatment_record",
                       "selection_panel": "record", "subject_id": h["subject"], "gold": text, "candidates": [text, foil],
                       "answer_space": {"RECORD": text, "FOIL": foil}})
    for p in source["practice"][:limit]:
        c, d = p["people"]
        qs.append({"question_id": f"{p['record_id']}:common", "text": p["prompt"].replace("Reply with only the name.", _suffix().strip()),
                   "kind": "common_control", "selection_panel": "common", "subject_id": p["subject"], "gold": p["answer"],
                   "candidates": [c, d], "answer_space": {"P0": c, "P1": d}})
    return qs


def closed_book_measurement_queries(source: dict, cid: str, *, limit: int | None = None) -> list[dict]:
    """Closed-book four-task readout of one (arm, version) condition."""
    world, cond = source["world"], source["conditions"][cid]
    return _task_queries(world, cond["arm"], source["histories"][:limit], prefix=f"{cid}:",
                         extra={"world": world, "arm": cond["arm"], "version": cond["version"]})


def reference_rule_queries(plan_block: dict, arm: str, *, limit: int | None = None) -> list[dict]:
    """Evaluation and teaching-check queries of one arm in a recorded reference-rule plan block."""
    queries = []
    for panel, key in (("evaluation", "evaluation_manifest"), ("teaching_check", "teaching_check_manifest")):
        rows = [r for r in plan_block[key] if r["arm"] == arm]
        subjects = list(dict.fromkeys(r["subject"] for r in rows))[:limit]
        for r in rows:
            if r["subject"] not in subjects:
                continue
            space = {"A": r["candidate_A"], "B": r["candidate_B"]}
            queries.append({"question_id": r["operation_id"], "text": r["prompt"], "candidates": [space["A"], space["B"]],
                            "answer_space": space, "gold": r["gold"], "arm": arm, "subject_id": r["subject"],
                            "year": r["year"], "panel": r.get("panel", "teaching_check"), "kind": r.get("panel", "teaching_check"),
                            "measurement_panel": panel, "accuracy_defined": r.get("accuracy_defined", True)})
    return queries


def static_rates(rows) -> dict:
    """Validity and correctness of static units per period (old, new)."""
    out = {}
    for panel in STATIC_PANELS:
        selected = [r for r in rows if r["kind"] == "static_pc_" + panel]
        if not selected:
            raise ValueError(f"missing static panel {panel}")
        out[panel] = {"n": len(selected), "validity": sum(bool(r["valid"]) for r in selected) / len(selected),
                      "correctness": sum(bool(r["correct"]) for r in selected) / len(selected)}
    return out


def acquired(static_by_block: list[dict], *, correctness: float = 0.90, validity: float = 0.95) -> dict:
    mean = lambda xs: sum(xs) / len(xs)
    pooled = {p: {k: mean([s[p][k] for s in static_by_block]) for k in ("correctness", "validity")} for p in STATIC_PANELS}
    return {"pooled_static": pooled, "n": len(static_by_block),
            "acquired": all(v["correctness"] >= correctness and v["validity"] >= validity for v in pooled.values())}
