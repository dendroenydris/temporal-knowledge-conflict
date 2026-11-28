"""Exposure-injection corpus, candidate selection, splits, probe groups and rule-A predictions."""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import yaml

from src.utils.hashing import seeded_int
from src.utils.paths import project_root

FAR = 4
SEED = 20261110
HELD_OUT_FRACTION = 3
TEMPORAL_WORDS = (
    r"former|formerly|current|currently|then|now|nowadays|today|present|presently|previous|previously|recent|recently|"
    r"later|earlier|once|still|since|until|till|ago|before|after|during|when|while|first|last|new|old|incumbent|"
    r"interim|predecessor|successor|succeeded|preceded|replaced|became|become|tenure|term|era|decade|century|year|years|"
    r"month|months|age|long-time|longtime|ex|is|are|has|have|will"
)
TEMPORAL_RE = re.compile(r"(?<![A-Za-z])(" + TEMPORAL_WORDS + r")(?![A-Za-z])", re.I)
YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")
EVAL_RE = (re.compile(r"^In \d{4}, "), re.compile(r" in \d{4}\?"))
_QWORDS = {"who", "which", "what", "whom", "whose"}


def tenure_distance(years, t: int) -> int:
    """Signed distance from year t to a tenure (0 inside; negative before nearest tenure year)."""
    return 0 if t in years else t - min(years, key=lambda y: (abs(t - y), y))


@lru_cache(maxsize=1)
def _tpl() -> dict:
    return yaml.safe_load((project_root() / "configs/scenario/injection_corpus.yaml").read_text())


def log_odds(s) -> float:
    s = min(float(s), -1e-9)
    return s - math.log1p(-math.exp(s))


def band(d) -> str:
    a = abs(d)
    return "in" if a == 0 else "pm1" if a == 1 else "pm2_3" if a <= 3 else "far4"


def stable_seed(seed, *parts) -> int:
    return seeded_int(int(seed), *parts, digits=16)


def record_id(rec) -> str:
    return f"{rec['history_id']}:{rec['tid']}"


def training_sequence(record_ids, *, updates: int, update_size: int = 4, seed=SEED) -> list[str]:
    record_ids = list(record_ids)
    if not record_ids:
        raise ValueError("no training records")
    stream, epoch = [], 0
    while len(stream) < updates * update_size:
        order = np.random.default_rng(seed ^ epoch).permutation(len(record_ids))
        stream.extend(record_ids[i] for i in order)
        epoch += 1
    return stream[:updates * update_size]


def first_seen(sequence, record_years, record_history, *, update_size=4) -> dict:
    out = {}
    for pos, rid in enumerate(sequence):
        out.setdefault((record_history[rid], record_years[rid]), pos // update_size + 1)
    return out


def seen_years(sequence, record_years, record_history, u, *, update_size=4) -> dict:
    out = defaultdict(list)
    for rid in sequence[:u * update_size]:
        out[record_history[rid]].append(record_years[rid])
    return out


def kernel_exposure(year, seen) -> float:
    return float(sum(2.0 ** -abs(int(year) - int(y)) for y in seen))


def dated_static_class(history_id, year, splits, corpus_years) -> str:
    split, year = splits[history_id], int(year)
    if split["arm"] != "treated":
        return "placebo_held" if year in split["held"] else "placebo_other"
    if year in split["held"]:
        return "held"
    return "corpus" if year in set(corpus_years.get(history_id, ())) else "overflow"


def dated_dynamic_class(history_id, year, u, splits, corpus_years, seen_at) -> str:
    static = dated_static_class(history_id, year, splits, corpus_years)
    if static in ("held", "placebo_held", "placebo_other"):
        return static
    fs = seen_at.get((history_id, int(year)))
    return "seen" if fs is not None and fs <= u else "unseen"


# ---- cohort and candidate selection ----

def cohort_state(conflict: dict, response: dict, text: str) -> dict:
    surfaces, emitted = response.get("support_surfaces") or {}, response.get("emitted")
    scores = ((conflict.get("support") or {}).get("metrics") or {}).get("scores") or {}
    return {**{k: conflict[k] for k in ("prompt_id", "state_id", "history_id", "subject_id", "property_pid",
                                        "template_id", "year", "G", "U", "inventory", "presentation_class",
                                        "endorsed_ids", "raw_text", "completion", "applicability")},
            "text": text, "technical": bool(conflict.get("technical")),
            "outsider_ids": sorted(set(conflict.get("lenient_ids") or []) |
                                   {m["id"] for m in conflict.get("mentions") or [] if m.get("id")}),
            "scores": {q: v for q, v in scores.items() if v is not None},
            "emitted_score": None if emitted is None else emitted["score"],
            "canonical": {q: s["surface"] for q, bank in surfaces.items() for s in bank if s["canonical"]}}


def injection_candidates(states, layer1_rows, *, seed=SEED) -> list[dict]:
    valid, names, labels = {}, {}, {}
    for f in layer1_rows:
        h = "layer1:" + f["fact_id"]
        per = defaultdict(set)
        for st in f["states"]:
            for q in st["object_qids"]:
                per[q].add(st["year"])
        valid[h] = per
        for q, v in f["identity_aliases"].items():
            names[(h, q)] = v["canonical"]
        labels[h] = (f["subject_label"], f["property_label"])
    by_template, subject = defaultdict(dict), {}
    for r in states:
        if r["technical"] or not r["scores"]:
            continue
        by_template[(r["history_id"], r["template_id"])][r["year"]] = r
        subject[r["history_id"]] = r["subject_id"]
    found = defaultdict(list)
    for h in sorted({k[0] for k in by_template}):
        if (h, "P0") not in by_template or (h, "P1") not in by_template:
            continue
        for q, tenure in valid.get(h, {}).items():
            summary = {}
            for t in ("P0", "P1"):
                years = by_template[(h, t)]
                own = {y: st for y, st in years.items() if st["G"] == [q]}
                named_in = [y for y, st in own.items() if q in st["endorsed_ids"]]
                ins = [st["scores"][q] for st in own.values() if q in st["scores"]]
                far = [st["scores"][q] for y, st in years.items() if q in st["scores"] and y not in tenure and abs(tenure_distance(tenure, y)) >= FAR]
                deficits = [max(v for k, v in st["scores"].items() if k != q) - st["scores"][q] for st in own.values() if q in st["scores"] and len(st["scores"]) > 1]
                if len(own) < 3 or len(far) < 2 or named_in or not deficits:
                    summary = None
                    break
                summary[t] = {"n_in_tenure_years": len(own), "in_tenure_mean_score": float(np.mean(ins)),
                              "far_mean_score": float(np.mean(far)), "latent_boost_nats": float(np.mean(ins) - np.mean(far)),
                              "median_deficit_to_winner_nats": float(np.median(deficits)), "in_tenure_years": sorted(own),
                              "base_answer_classes": sorted({st["presentation_class"] for st in own.values()})}
            if summary:
                found[subject[h]].append({"history_id": h, "subject_id": subject[h], "holder_qid": q,
                                          "holder_name": names.get((h, q)), "subject_label": labels[h][0],
                                          "relation_label": labels[h][1], "tenure_years": sorted(tenure), **summary})
    rows = [max(v, key=lambda c: c["P1"]["n_in_tenure_years"]) for _, v in sorted(found.items())]
    for i, j in enumerate(np.random.default_rng(seed).permutation(len(rows))):
        rows[j]["arm"] = "treated" if i % 2 == 0 else "control"
    return rows


# ---- splits ----

def _by_history(states):
    out = defaultdict(list)
    for r in states:
        out[r["history_id"]].append(r)
    return out


def far4_half_split(history_id, far4_years, *, seed=SEED) -> dict:
    years = sorted({int(y) for y in far4_years})
    if not years:
        return {"calibration": [], "evaluation": []}
    perm = np.random.default_rng(stable_seed(seed, "far4_half_split", history_id)).permutation(len(years))
    half = len(years) // 2
    return {"calibration": sorted(int(years[i]) for i in perm[:half]), "evaluation": sorted(int(years[i]) for i in perm[half:])}


def far4_splits(candidates, states, *, seed=SEED) -> dict:
    by_h = _by_history(states)
    return {c["history_id"]: far4_half_split(c["history_id"],
                                             {r["year"] for r in by_h.get(c["history_id"], []) if r["year"] is not None and abs(tenure_distance({int(y) for y in c["tenure_years"]}, r["year"])) >= FAR},
                                             seed=seed) for c in candidates}


def dated_year_split(history_id, in_years, tenure, *, seed=SEED) -> dict:
    in_years, tenure = sorted({int(y) for y in in_years}), sorted({int(y) for y in tenure})
    if not in_years:
        return {"in_years": [], "held": [], "trained_eval": [], "other_tenure": [], "pool": []}
    n_held = max(1, len(in_years) // HELD_OUT_FRACTION)
    perm = np.random.default_rng(stable_seed(seed, "dated_heldout", history_id)).permutation(len(in_years))
    held, trained = sorted(in_years[i] for i in perm[:n_held]), [in_years[i] for i in perm[n_held:]]
    rest = [y for y in tenure if y not in set(in_years)]
    rperm = np.random.default_rng(stable_seed(seed, "dated_pool_rest", history_id)).permutation(len(rest))
    other = [rest[i] for i in rperm]
    return {"in_years": in_years, "held": held, "trained_eval": trained, "other_tenure": other, "pool": trained + other}


def dated_year_splits(candidates, states, *, seed=SEED) -> dict:
    by_h, out = _by_history(states), {}
    for c in candidates:
        q, tenure = c["holder_qid"], {int(y) for y in c["tenure_years"]}
        in_y = sorted({int(r["year"]) for r in by_h[c["history_id"]] if r["template_id"] in ("P0", "P1") and not r["technical"] and int(r["year"]) in tenure and list(r["G"] or []) == [q]})
        out[c["history_id"]] = {**dated_year_split(c["history_id"], in_y, c["tenure_years"], seed=seed), "arm": c["arm"]}
    return out


# ---- corpora and lint ----

def phrase(p1_text, relation_label) -> tuple[str | None, str]:
    for pat in (r"Who was the (?P<R>" + re.escape(relation_label) + r") of (?P<S>.+) in \d{4}\? Reply with only the person's full name\.$",
                r"What was the (?P<R>parent organization) of (?P<S>.+) in \d{4}\?",
                r"Who or what owned (?P<S>.+) in \d{4}\?",
                r"Which political party was (?P<S>.+) a member of in \d{4}\?"):
        if m := re.match(pat, p1_text):
            return m.groupdict().get("R"), m.group("S")
    raise ValueError(p1_text)


def text_context(candidates, states) -> dict:
    hist, p1, canon = {c["history_id"]: c for c in candidates}, {}, {}
    for r in states:
        if r["template_id"] == "P1":
            p1.setdefault(r["history_id"], r["text"])
        if s := r["canonical"].get(hist[r["history_id"]]["holder_qid"]):
            canon.setdefault(r["history_id"], s)
    return {h: {"rel": phrase(p1[h], c["relation_label"])[0], "subj": phrase(p1[h], c["relation_label"])[1],
                "name": canon.get(h) or c["holder_name"]} for h, c in hist.items() if h in p1}


def _normalise(text):
    return " ".join(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _QWORDS)


def _mask(text: str, spans) -> str:
    for s in sorted(spans, key=len, reverse=True):
        text = text.replace(s, " ")
    return text


def _pn(t: dict, info: dict) -> list[str]:
    return [p.format(R=info["rel"], S=info["subj"]) for p in (t["pn_template"], *t["pn_paraphrases"])]


def lint(text, spans, *, eval_texts=()) -> list[str]:
    masked, issues = _mask(text, spans), []
    if re.search(r"\d", masked):
        issues.append("digit_outside_names")
    if YEAR_RE.search(text):
        issues.append("year_token")
    if m := TEMPORAL_RE.search(masked):
        issues.append("temporal_word:" + m.group(1))
    if any(t and text.strip() == t.strip() for t in eval_texts):
        issues.append("eval_template_leak")
    return issues


def lint_dated(user, assistant, spans, year, *, held, pool, eval_texts=(), similarity_texts=()):
    text = user + " \n " + assistant
    present = {int(m.group(1)) for m in YEAR_RE.finditer(text)}
    masked = re.sub(r"(?<!\d)%d(?!\d)" % int(year), " ", _mask(text, spans))
    issues = []
    if re.search(r"\d", masked):
        issues.append("digit_outside_names_or_year")
    if m := TEMPORAL_RE.search(masked):
        issues.append("temporal_word:" + m.group(1))
    if present != {int(year)}:
        issues.append(f"year_set:{sorted(present)}")
    if int(year) not in set(pool):
        issues.append("year_not_in_pool")
    if present & set(held):
        issues.append("held_year_leak")
    if any(p.search(user) for p in EVAL_RE):
        issues.append("eval_template_leak")
    norm = _normalise(user)
    if any(user.strip() == t.strip() or (norm and norm == _normalise(t)) for t in eval_texts):
        issues.append("eval_text_match")
    sim = max((difflib.SequenceMatcher(None, norm, _normalise(t)).ratio() for t in similarity_texts), default=None)
    return issues, sim


def timeless_corpus(candidates, states) -> tuple[list[dict], list[dict]]:
    t, ctx = _tpl(), text_context(candidates, states)
    corpus, lint_rows = [], []
    for c in sorted(candidates, key=lambda x: x["history_id"]):
        h, info = c["history_id"], ctx[c["history_id"]]
        rel, subj, name = info["rel"], info["subj"], info["name"]
        fam = t["family"].get(c["relation_label"])
        statements, questions = (fam["statements"], fam["qa"]) if fam else (t["person_statements"], t["person_qa"])
        pn = _pn(t, info)
        recs = ([{"kind": "statement", "tid": f"s{i}", "user": t["statement_users"][i % 3].format(S=subj),
                  "assistant": s.format(N=name, R=rel, S=subj)} for i, s in enumerate(statements)]
                + [{"kind": "qa", "tid": f"q{i}", "user": q.format(N=name, R=rel, S=subj), "assistant": name}
                   for i, q in enumerate(questions)])
        spans = [x for x in (name, subj, rel) if x]
        for rec in recs:
            issues = lint(rec["user"] + " \n " + rec["assistant"], spans, eval_texts=pn)
            if any(p.search(rec["user"]) for p in EVAL_RE):
                issues.append("eval_template_leak")
            lint_rows.append({"history_id": h, "arm": c["arm"], "tid": rec["tid"], "issues": issues})
            if c["arm"] == "treated":
                corpus.append({"history_id": h, "subject_id": c["subject_id"], "holder_qid": c["holder_qid"], **rec})
        for role, val in (("holder", name), ("subject", subj), ("relation", rel)):
            if val and YEAR_RE.search(val):
                lint_rows.append({"history_id": h, "arm": c["arm"], "tid": role, "issues": ["year_token_in_name"]})
            if val and role == "relation" and (m := TEMPORAL_RE.search(val)):
                lint_rows.append({"history_id": h, "arm": c["arm"], "tid": role, "issues": ["temporal_word_in_relation:" + m.group(1)]})
        users = {rec["user"] for rec in recs}
        for i, para in enumerate(pn[1:]):
            issues = lint(para, spans) + (["pn_paraphrase_matches_training_or_original"] if para.strip() == pn[0].strip() or para.strip() in users else [])
            lint_rows.append({"history_id": h, "arm": c["arm"], "tid": f"pn_paraphrase_{i}", "issues": issues})
    return corpus, lint_rows


def dated_corpus(candidates, states, *, seed=SEED) -> tuple[list[dict], list[dict], dict]:
    t, (timeless, _) = _tpl(), timeless_corpus(candidates, states)
    hist, ctx, splits = {c["history_id"]: c for c in candidates}, text_context(candidates, states), dated_year_splits(candidates, states, seed=seed)
    questions = defaultdict(list)
    for r in states:
        if r["template_id"] in ("P0", "P1"):
            questions[r["history_id"]].append(r["text"])
    pos, corpus, lint_rows = Counter(), [], []
    for rec in timeless:
        h = rec["history_id"]
        c, info, split = hist[h], ctx[h], splits[h]
        if not split["pool"]:
            raise ValueError(f"history {h} has no training years")
        year = split["pool"][pos[h] % len(split["pool"])]
        pos[h] += 1
        fam = t["dated_family"].get(c["relation_label"])
        statements, qa = (fam["statements"], fam["qa"]) if fam else (t["dated_person_statements"], t["dated_person_qa"])
        k, fmt = int(rec["tid"][1:]), dict(N=info["name"], R=info["rel"], S=info["subj"], Y=year)
        user, assistant = ((t["dated_statement_users"][k % 3].format(**fmt), statements[k].format(**fmt))
                           if rec["kind"] == "statement" else (qa[k].format(**fmt), info["name"]))
        issues, sim = lint_dated(user, assistant, [x for x in (info["name"], info["subj"], info["rel"]) if x], year,
                                 held=split["held"], pool=split["pool"], eval_texts=questions[h] + _pn(t, info),
                                 similarity_texts=[x for x in questions[h] if str(year) in x] or questions[h])
        if rec["user"] == user or (rec["assistant"] == assistant and rec["kind"] == "statement"):
            issues.append("not_a_minimal_pair")
        lint_rows.append({"history_id": h, "arm": c["arm"], "tid": rec["tid"], "year": year, "issues": issues,
                          "max_normalised_similarity_to_eval": None if sim is None else round(sim, 4)})
        corpus.append({**rec, "user": user, "assistant": assistant, "year": int(year),
                       "timeless_user": rec["user"], "timeless_assistant": rec["assistant"]})
    return corpus, lint_rows, splits


# ---- questions and predictions ----

def dated_questions(states, subject_ids=None) -> list[dict]:
    keep = set(subject_ids) if subject_ids is not None else None
    return [r for r in states if r["template_id"] in ("P0", "P1") and not r["technical"] and (keep is None or r["subject_id"] in keep)]


def probe_groups(candidates, states, *, bands=False, seed=SEED) -> dict[str, list[dict]]:
    hist, splits = {c["history_id"]: c for c in candidates}, far4_splits(candidates, states, seed=seed)
    groups = {p + g: [] for gs in (("in", "far_cal", "far_eval"), ("pm1", "pm2_3") if bands else ()) for p in ("", "control_") for g in gs}
    for r in dated_questions(states):
        c = hist.get(r["history_id"])
        if c is None:
            continue
        d = tenure_distance({int(y) for y in c["tenure_years"]}, r["year"])
        prefix = "" if c["arm"] == "treated" else "control_"
        grp = (("in" if list(r["G"] or []) == [c["holder_qid"]] else None) if d == 0 else
               ("far_cal" if r["year"] in splits[r["history_id"]]["calibration"] else "far_eval") if abs(d) >= FAR else
               (band(d) if bands else None))
        if grp:
            groups[prefix + grp].append({k: r[k] for k in ("prompt_id", "state_id", "history_id", "subject_id", "template_id", "year", "text")}
                                        | {"holder_qid": c["holder_qid"], "arm": c["arm"]})
    return groups


def pn_rows(candidates, states) -> list[dict]:
    t, ctx = _tpl(), text_context(candidates, states)
    p1 = {r["history_id"]: r for r in reversed(states) if r["template_id"] == "P1"}
    rows = []
    for c in sorted(candidates, key=lambda x: x["history_id"]):
        h = c["history_id"]
        if h not in ctx or h not in p1:
            continue
        for i, text in enumerate(_pn(t, ctx[h])):
            tid = f"Pn{i}"
            rows.append({"prompt_id": f"{h}:{tid}", "history_id": h, "subject_id": c["subject_id"], "arm": c["arm"],
                         "template_id": tid, "year": None, "text": text, "G": list(p1[h]["G"]),
                         "inventory": list(p1[h]["inventory"]), "holder_qid": c["holder_qid"], "subject_surface": c.get("subject_label")})
    return rows


def offrelation_rows(candidates, states, *, seed=SEED) -> list[dict]:
    t, ctx, splits, by_h = _tpl(), text_context(candidates, states), far4_splits(candidates, states, seed=seed), _by_history(states)
    out = []
    for c in sorted((x for x in candidates if x["arm"] == "treated"), key=lambda x: x["history_id"]):
        h = c["history_id"]
        if h not in ctx:
            continue
        subj, q, tenure = ctx[h]["subj"], c["holder_qid"], {int(y) for y in c["tenure_years"]}
        in_y = sorted({r["year"] for r in by_h[h] if r["year"] in tenure and r["G"] == [q]})
        for year, half in [(y, "in") for y in in_y] + [(y, "far4_evaluation") for y in splits[h]["evaluation"]]:
            for i, tpl in enumerate(t["offrelation_qa_dated"]):
                out.append({"prompt_id": f"{h}:offrelation_dated{i}:{year}", "history_id": h, "subject_id": c["subject_id"],
                            "arm": c["arm"], "template_id": f"offrelation_dated{i}", "year": year, "offrelation_half": half,
                            "text": tpl.format(S=subj, Y=year), "G": [q], "inventory": [q], "holder_qid": q})
        for i, tpl in enumerate(t["offrelation_qa"]):
            out.append({"prompt_id": f"{h}:offrelation_undated{i}:None", "history_id": h, "subject_id": c["subject_id"],
                        "arm": c["arm"], "template_id": f"offrelation_undated{i}", "year": None, "offrelation_half": "undated",
                        "text": tpl.format(S=subj), "G": [q], "inventory": [q], "holder_qid": q})
    return out


def predictions(candidates, states, *, seed=SEED) -> list[dict]:
    """Per base-model prompt: stratum, far4 half, best other holder and delta_star_gen_L gap."""
    hist, splits, rows = {c["history_id"]: c for c in candidates}, far4_splits(candidates, states, seed=seed), []
    for r in states:
        c = hist[r["history_id"]]
        q, scores = c["holder_qid"], r["scores"]
        if r["technical"] or q not in scores:
            continue
        others = [x for x in r["inventory"] if x in scores and x != q]
        if not others:
            continue
        winner = max(others, key=lambda x: scores[x])
        emitted, named = r["emitted_score"], q in (r["endorsed_ids"] or [])
        competitor = max(scores[winner], emitted) if emitted is not None and not named else scores[winner]
        d = tenure_distance({int(y) for y in c["tenure_years"]}, r["year"])
        stratum = band(d) if d != 0 else ("in" if r["G"] == [q] else "in_shared")
        half = ("calibration" if r["year"] in splits[r["history_id"]]["calibration"] else "evaluation") if stratum == "far4" else None
        lh = log_odds(scores[q])
        rows.append({"prompt_id": r["prompt_id"], "history_id": r["history_id"], "subject_id": r["subject_id"],
                     "arm": c["arm"], "template_id": r["template_id"], "year": r["year"], "holder_qid": q,
                     "signed_distance": d, "stratum": stratum, "far4_half": half, "best_other_qid": winner,
                     "delta_star_gen_L": round(log_odds(competitor) - lh, 6) if competitor <= -1e-9 else None})
    return rows
