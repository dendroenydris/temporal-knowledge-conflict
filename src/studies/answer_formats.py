"""Wrong-period answer-format probes with matched controls, and unresolved-answer label sampling."""
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.core import table
from src.core.answer.resolve import display_names, name_surfaces
from src.data.history import identity_names, read_support
from src.data.materials import load_materials
from src.data.prompts import AnswerFormat, annual_question, load_templates, recognition_question
from src.study.runner import run_info
from src.study.text import TextJob, run_text, write_estimates
from src.utils.formats import read_jsonl, write_jsonl
from src.utils.hashing import seeded_key

FORMS = {"year_first": "P0", "year_last": "P1", "undated": "Pn", "recall": "recall", "verify": "recognition"}
PROBE_FORMS = {"V": "verify", "Vq": "verify_question", "foil": "verify", "F": "forced_choice", "R": "start_stop"}
TIERS = ("0", "A", "B", "C")


# ---- audit planning & quantities ----

def _distance_bin(d):
    return "unknown" if d is None else str(d) if d <= 1 else "2-4" if d <= 4 else ">=5"


def _kbin(k):
    return "unavailable" if k is None else ("0", "1", ">=2")[min(k, 2)]


def _holder_bin(k: int) -> str:
    return "2" if k == 2 else "3" if k == 3 else "4-5" if k <= 5 else "6+"


def _oracle_label(timeline, year, gold, comp) -> str:
    a = set(timeline[year]["applicable_ids"]) if year in timeline else set()
    return "empty" if not a else "gold+comp" if {gold, comp} <= a else "gold" if gold in a else "comp" if comp in a else "other"


def _direction(identity, year, timeline):
    years = sorted(y for y, a in timeline.items() if identity in a["applicable_ids"])
    if not years:
        return "unknown", None
    side = "earlier" if years[-1] < year else "later" if years[0] > year else "mixed"
    nearest = min(years, key=lambda y: (abs(y - year), y))
    return side, nearest - year


def _boundary_bin(year, timeline):
    if not timeline[year]["applicable_ids"]:
        return "unknown"
    states = [(y, tuple(sorted(a["applicable_ids"]))) for y, a in sorted(timeline.items())]
    changes = [y for (_, before), (y, after) in zip(states, states[1:]) if after != before]
    return _distance_bin(min((min(abs(year - c), abs(year - (c - 1))) for c in changes), default=None))


def _undated_holders(score_rows) -> dict[str, str | None]:
    out = {}
    for r in score_rows:
        if r["template_id"] != "Pn":
            continue
        ident = r["identity_ids"][0] if r["tier"] not in (None, "ambiguous") else None
        out[r["history_id"]] = ident
    return out


def _recalled_holders(recall_rows, scores, holders) -> dict[str, set | None]:
    out = {}
    for s in recall_rows:
        r = scores.get(s["prompt_id"])
        out[s["history_id"]] = None if r is None or r.get("unavailable") else (
            set(r.get("recalled_ids") or []) | set(r.get("outside_history_ids") or [])) & set(holders[s["history_id"]])
    return out


def _years_of(tl, x):
    return sorted(y for y, a in tl.items() if x in a["applicable_ids"])


def _run_of(years, y):
    s, lo, hi = set(years), y, y
    while lo - 1 in s:
        lo -= 1
    while hi + 1 in s:
        hi += 1
    return lo, hi


def _geometry(tl, T, gold, comp, window):
    lo_year, hi_year = window
    gy, cy = _years_of(tl, gold), _years_of(tl, comp)
    _, signed = _direction(comp, T, tl)
    y_w = T + signed
    side = 1 if signed > 0 else -1
    g_lo, g_hi = _run_of(gy, T)
    w_lo, w_hi = _run_of(cy, y_w)
    e_g, e_w = (g_hi, w_lo) if side > 0 else (g_lo, w_hi)
    ext = abs(T - (g_lo if side > 0 else g_hi))
    cand = {"y_g*": T - side * min(3, ext) if ext else None, "T-1": T - 1, "T": T, "T+1": T + 1,
            "mid": T + side * (abs(T - y_w) // 2) if abs(T - y_w) >= 3 else None, "y_w": y_w}
    anchors = {k: v for k, v in cand.items() if v is not None and lo_year <= v <= hi_year}
    lo, hi = min(anchors.values()), max(anchors.values())
    local = (len(tl[T]["applicable_ids"]) == 1 and not set(tl[T]["uncertain_ids"]) - {comp}
             and e_w - e_g in (0, side)
             and all(y in tl and set(tl[y]["applicable_ids"]) | set(tl[y]["uncertain_ids"]) <= {gold, comp}
                     for y in range(min(T, y_w), max(T, y_w) + 1))
             and not any(lo <= y <= hi and not g_lo <= y <= g_hi for y in gy)
             and not any(lo <= y <= hi and not w_lo <= y <= w_hi for y in cy))
    return {"y_w": y_w, "side": side, "R_g": [g_lo, g_hi], "R_w": [w_lo, w_hi], "e_g": e_g, "e_w": e_w,
            "y_g*_defined": cand["y_g*"] is not None, "anchors": anchors,
            "anchor_labels": {k: _oracle_label(tl, y, gold, comp) for k, y in anchors.items()},
            "local": local, "wd": abs(y_w - T), "wd_bin": _distance_bin(abs(y_w - T)),
            "qd": _boundary_bin(T, tl)}


def _adjacent_set(tl, T):
    single = {y: a["applicable_ids"][0] for y, a in tl.items()
              if a["evaluable"] and len(a["applicable_ids"]) == 1 and not a["uncertain_ids"]}
    cur, adj = single.get(T), set()
    for sg in (1, -1):
        for yy in sorted((yy for yy in single if (yy - T) * sg > 0), key=lambda yy: abs(yy - T)):
            if single[yy] != cur:
                adj.add(single[yy])
                break
    return adj


def _match_controls(wp, correct, tl, holders, pn, krec, pid_of, subject_of, surf, key, window):
    geo = lru_cache(maxsize=None)(lambda h, T, g, c: _geometry(tl[h], T, g, c, window))
    blocked = lambda h, T, x: x in tl[h][T]["applicable_ids"] or x in tl[h][T]["uncertain_ids"]
    is_pn = lambda h, x: pn.get(h) == x

    def comps(h, T, gold, exclude_pair):
        return [x for x in holders[h] if x in surf and not blocked(h, T, x) and _years_of(tl[h], x)
                and (exclude_pair is None or {gold, x} != exclude_pair)]

    def best_comp(role, c, cell, xs):
        h, T, gold = c
        g0 = cell["geo"]
        return min(xs, key=lambda x: (is_pn(h, x) != is_pn(cell["history"], cell["comp"]),
                                      geo(h, T, gold, x)["side"] != g0["side"],
                                      geo(h, T, gold, x)["wd_bin"] != g0["wd_bin"],
                                      geo(h, T, gold, x)["local"] != g0["local"],
                                      key(role + "-competitor", cell["history"], cell["T"], x)))

    pool_c = defaultdict(list)
    for h, cs in correct.items():
        for T, gold in cs:
            if comps(h, T, gold, None):
                pool_c[(pid_of[h], _holder_bin(len(holders[h])), krec[h], _boundary_bin(T, tl[h]))].append(
                    (h, T, gold))
    out, used_c = {}, set()
    for cell in sorted(wp, key=lambda c: (c["history"], c["T"])):
        h, T, g, w, G = cell["history"], cell["T"], cell["gold"], cell["comp"], cell["geo"]
        res = {}
        mirror = G["e_w"] + G["side"] * abs(T - G["e_g"])
        c0 = [(T2, gold) for T2, gold in correct[h]
              if gold == w and G["R_w"][0] <= T2 <= G["R_w"][1] and not blocked(h, T2, g)]
        res["0"] = (h, *min(c0, key=lambda c: (abs(c[0] - mirror), key("0", h, T, c[0]))), g) if c0 else None
        same = lambda q: (q["qd"] == G["qd"] and q["side"] == G["side"] and q["wd_bin"] == G["wd_bin"]
                          and q["local"] == G["local"])
        cA = [(T2, gold) for T2, gold in correct[h] if gold == g and not blocked(h, T2, w) and same(geo(h, T2, g, w))]
        res["A"] = (h, *min(cA, key=lambda c: (abs(c[0] - T), key("A", h, T, c[0]))), w) if cA else None
        cB = [(T2, gold) for T2, gold in correct[h]
              if _boundary_bin(T2, tl[h]) == G["qd"] and comps(h, T2, gold, {g, w})]
        if cB:
            T2, gold = min(cB, key=lambda c: (abs(c[0] - T), key("B", h, T, c[0])))
            res["B"] = (h, T2, gold, best_comp("B", (h, T2, gold), cell, comps(h, T2, gold, {g, w})))
        else:
            res["B"] = None
        cC = [c for c in pool_c.get((pid_of[h], _holder_bin(len(holders[h])), krec[h], G["qd"]), [])
              if subject_of[c[0]] != cell["subject"]]
        available_c = bool(cC)
        probe_c = res["0"] is None and res["A"] is None and res["B"] is None
        cC = [c for c in cC if (c[0], c[1]) not in used_c] if probe_c else []
        if cC:
            hC, T2, gold = min(cC, key=lambda c: key("C", h, T, f"{c[0]}:{c[1]}"))
            used_c.add((hC, T2))
            res["C"] = (hC, T2, gold, best_comp("C", (hC, T2, gold), cell, comps(hC, T2, gold, None)))
        else:
            res["C"] = None
        avail = {"0": res["0"] is not None, "A": res["A"] is not None, "B": res["B"] is not None, "C": available_c}
        probed = [t for t in ("0", "A") if res[t]] or (["B"] if res["B"] else ["C"] if res["C"] else [])
        out[cell["unit_id"]] = {"available": avail, "probed": {t: list(res[t]) for t in probed},
                                "C_exhausted": probe_c and available_c and res["C"] is None}
    return out, geo


def probe_texts(templates, probes, row):
    pid, subject = row["property_pid"], row["subject_surface"]
    role = row.get("role", "")
    person = pid in templates["person_relations"]

    def verify(x, y):
        return recognition_question(templates, pid, role=role, subject=subject, year=y, answer=x)

    def verify_question(x, T):
        template = probes["vq_person"] if person else probes["vq"][pid]
        fields = {"role": role.replace("-", " ")} if person else {}
        return template.format(x=x, subject=subject, T=T, **fields) + probes["yes_no_instruction"]

    def forced(y, a, b):
        prompt = annual_question(templates, "P0", {**row, "year": y})
        i = prompt.index("?")
        return f"{prompt[:i]}: {a} or {b}{prompt[i:]}"

    def start_stop(x, verb):
        template = probes["r_person"] if person else probes["r"]
        fields = {"role": role.replace("-", " "), "x": x} if person else {"predicate": probes["r_predicate"][pid].format(x=x)}
        return template.format(verb=verb, subject=subject, **fields) + probes["year_instruction"]

    return verify, verify_question, forced, start_stop


def _unit_prompt_ids(u):
    p = u["probes"]
    ids = [v for d in p["V"].values() for v in d.values()] + list(p["Vq"].values()) + ([p["foil"]] if p["foil"] else [])
    return ids + [v for d in p["F"].values() for v in d.values()] + list(p["R"].values())


def plan_units(scores, materials, support, surf, e, model_key):
    p = e.plan
    key = lambda role, h, T, cand: seeded_key(p.hash_namespace, role, model_key, h, T, cand)
    window, tier = tuple(p.window), e.tier
    holders = {h: s.holders for h, s in support.items()}
    tl_all = {h: {y: s.applicability(y, tier) for y in sorted(s.years)} for h, s in support.items()}
    p0row = {r["state_id"]: r for r in materials["annual"] if r["template_id"] == "P0"}
    p1pid = {r["state_id"]: r["prompt_id"] for r in materials["annual"] if r["template_id"] == "P1"}
    rowh = {}
    for r in p0row.values():
        rowh.setdefault(r["history_id"], r)
    pid_of = {h: r["property_pid"] for h, r in rowh.items()}
    subject_of = {h: r["subject_id"] for h, r in rowh.items()}
    pn = {h: q for h, q in _undated_holders(
        [scores[r["prompt_id"]] for r in materials["annual"] if r["template_id"] == "Pn" and r["prompt_id"] in scores]
    ).items() if q}
    krec = {h: _kbin(None if rec is None else len(rec))
            for h, rec in _recalled_holders(materials["recall"], scores, holders).items()}
    p1cat = lambda sid: {"wrong_period": "WP", "correct": "correct"}.get(
        (scores.get(p1pid.get(sid)) or {}).get("category"), "other")
    wp, correct = [], defaultdict(list)
    for sid, row in p0row.items():
        r = scores.get(row["prompt_id"])
        if r is None or not r.get("identity_ids"):
            continue
        h, T, x = row["history_id"], row["year"], r["identity_ids"][0]
        tl = tl_all[h]
        if r["category"] == "correct" and x in surf:
            correct[h].append((T, x))
        if r["category"] != "wrong_period" or x not in holders[h] or x in tl[T]["applicable_ids"]:
            continue
        _, signed = _direction(x, T, tl)
        if signed is None:
            continue
        if len(tl[T]["applicable_ids"]) == 1:
            g = tl[T]["applicable_ids"][0]
        else:
            g = min(tl[T]["applicable_ids"], key=lambda a: (min(abs(y - (T + signed)) for y in _years_of(tl, a)), key("gold", h, T, a)))
        wp.append({"kind": "WP", "unit_id": f"WP|{sid}", "state_id": sid, "subject": row["subject_id"], "history": h,
                   "T": T, "gold": g, "comp": x, "multi_applicable": len(tl[T]["applicable_ids"]) > 1})
    for h in correct:
        correct[h].sort()
    for c in wp:
        c["geo"] = _geometry(tl_all[c["history"]], c["T"], c["gold"], c["comp"], window)
    wp = [c for c in wp if c["gold"] in surf and c["comp"] in surf]
    matches, geo = _match_controls(wp, correct, tl_all, holders, pn, krec, pid_of, subject_of, surf, key, window)
    describe = lambda h, T, comp, sid: {"comp_is_pn": pn.get(h) == comp, "adjacent": comp in _adjacent_set(tl_all[h], T),
                                        "K_recall": krec[h], "holders_bin": _holder_bin(len(holders[h])),
                                        "pid": pid_of[h], "P1_category": p1cat(sid)}
    units = {}
    for c in wp:
        h, T = c["history"], c["T"]
        c.update(describe(h, T, c["comp"], c["state_id"]), tiers=matches[c["unit_id"]])
        units[c["unit_id"]] = c
        for t, (hc, Tc, gold, comp) in matches[c["unit_id"]]["probed"].items():
            uid = f"CTRL|{hc}:{Tc}|{gold}|{comp}"
            c["tiers"]["probed"][t] = uid
            if uid not in units:
                sid = f"{hc}:{Tc}"
                units[uid] = {"kind": "control", "unit_id": uid, "state_id": sid, "subject": subject_of[hc],
                              "history": hc, "T": Tc, "gold": gold, "comp": comp,
                              "multi_applicable": len(tl_all[hc][Tc]["applicable_ids"]) > 1,
                              "geo": geo(hc, Tc, gold, comp), **describe(hc, Tc, comp, sid)}
    inv = {r["history_id"]: r for r in materials["inventory"]}
    for u in units.values():
        h = u["history"]
        hist = set(holders[h]) | {c["candidate_id"] for c in inv[h]["historical"]}
        zs = [z["candidate_id"] for z in inv[h]["foils"] if z["candidate_id"] not in hist and z["candidate_id"] in surf]
        u["foil"] = min(zs, key=lambda z: key("foil", h, u["T"], z)) if zs else None
    templates = load_templates(e.templates)
    prompts = {}

    def add(kind, base, answers, subject):
        pid = seeded_key(base)[:20]
        prompts.setdefault(pid, {"kind": kind, "base_text": base, "answers": answers, "subject": subject})
        return pid

    yn = {"Yes": "Yes", "No": "No"}
    for u in units.values():
        row, G, T, s = p0row[u["state_id"]], u["geo"], u["T"], u["subject"]
        sg, sc = surf[u["gold"]], surf[u["comp"]]
        verify, verify_question, forced, start_stop = probe_texts(templates, e.probes, row)
        probes = {"V": {role: {k: add("V", verify(x, y), yn, s) for k, y in G["anchors"].items()}
                        for role, x in (("gold", sg), ("comp", sc))},
                  "Vq": {role: add("Vq", verify_question(x, T), yn, s) for role, x in (("gold", sg), ("comp", sc))},
                  "foil": add("foil", verify(surf[u["foil"]], T), yn, s) if u["foil"] else None}
        names = {u["gold"]: sg, u["comp"]: sc}
        probes["F"] = {k: {"comp_first": add("F", forced(y, sc, sg), names, s),
                           "gold_first": add("F", forced(y, sg, sc), names, s)}
                       for k, y in (("T", T), ("y_w", G["y_w"]))}
        verbs = {"comp": "start", "gold": "stop"} if G["side"] > 0 else {"comp": "stop", "gold": "start"}
        probes["R"] = {role: add("R", start_stop(x, verbs[role]), {}, s) for role, x in (("comp", sc), ("gold", sg))}
        probes["R_verbs"] = verbs
        u["probes"] = probes

    wp_subjects = sorted({u["subject"] for u in units.values() if u["kind"] == "WP"})
    by_seed_key = sorted(wp_subjects, key=lambda s: seeded_key(f"{p.hash_namespace}.smoke", s))
    full_gen_subjects = by_seed_key[:p.full_generation_subjects]
    full_gen_units = {u["unit_id"] for u in units.values() if u["kind"] == "WP" and u["subject"] in full_gen_subjects}
    full_gen_units |= {uid for u in units.values() if u["unit_id"] in full_gen_units for uid in u["tiers"]["probed"].values()}
    full_gen_pids = {pid for uid in full_gen_units for pid in _unit_prompt_ids(units[uid])}
    for pid, pr in prompts.items():
        greedy = int(seeded_key(f"{p.hash_namespace}.greedy", pid), 16) % p.greedy_every == 0
        cap = p.r_max_new[e.answer_format] if pr["kind"] == "R" else (
            p.gen_max_new[pr["kind"]] if greedy or pid in full_gen_pids else 0)
        pr.update(prompt_id=pid, gen_max_new=cap, greedy_sample=greedy, full_generation=pid in full_gen_pids)
    return units, prompts


def first_cells(units, prompts, limit):
    wp = sorted(u for u in units if units[u]["kind"] == "WP")[:limit]
    kept = set(wp) | {uid for u in wp for uid in units[u]["tiers"]["probed"].values()}
    pids = {pid for uid in kept for pid in _unit_prompt_ids(units[uid])}
    return {u: units[u] for u in kept}, {pid: pr for pid, pr in prompts.items() if pid in pids}


def verification_margin(unit, bank):
    """At the asked year, the competitor's Yes/No margin minus the applicable holder's."""
    probes = unit["probes"]["V"]
    gold, comp = (bank.get(probes[role].get("T"), {}) for role in ("gold", "comp"))
    if {"Yes", "No"} <= gold.keys() and {"Yes", "No"} <= comp.keys():
        return (comp["Yes"] - comp["No"]) - (gold["Yes"] - gold["No"])
    return None


# ---- stages ----

def saved_answers(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return table.read(Path(path), "rows").to_dict("records")


def audit_scores(rows):
    return {r["unit"]: {"template_id": FORMS[r["form"]], "history_id": r["history"], "identity_ids": r["identities"],
                        "category": r.get("category"), "tier": r.get("tier"), "recalled_ids": r["identities"],
                        "unavailable": not r.get("recall_available")}
            for r in rows if r.get("state_kind") in ("annual", "recall") and r["form"] in FORMS}


def _raw(text, done, missing, scores):
    return {"text": text, "done": done}


def audit(cfg, out):
    from src.models import load_model

    e = cfg.study
    materials = load_materials(e.inputs.materials)
    names = display_names(list(e.inputs.name_caches), materials["inventory"])
    units, prompts = plan_units(audit_scores(saved_answers(e.inputs.known)), materials,
                                   read_support(e.inputs.support), names, e, e.draw_key or cfg.model.name)
    if e.limit:
        units, prompts = first_cells(units, prompts, e.limit)
    if not units:
        raise ValueError("the audit has no qualifying wrong-period cells")
    fmt = AnswerFormat(e.answer_format)
    jobs = [TextJob(fmt.question(p["base_text"]), {"unit": pid, "subject": p["subject"],
                    "form": PROBE_FORMS[p["kind"]], "question": p["kind"]}, _raw,
                    {k: fmt.emitted(v) for k, v in p["answers"].items()}, p["gen_max_new"])
            for pid, p in prompts.items()]
    run_text(load_model(cfg.model), jobs, out, run_info(cfg) | {"study": "answers"}, batch=e.batch, extra={})
    write_jsonl(out / "units.jsonl", units.values())
    write_jsonl(out / "plan.jsonl", ({**p, "answer_format": fmt.name} for p in prompts.values()))


def audit_values(units, rows, scores):
    by_row = table.score_bank(scores)
    bank = {r.unit: by_row.get(r.row, {}) for r in rows.itertuples(index=False) if not r.missing}
    margins = {u["unit_id"]: verification_margin(u, bank) for u in units}
    values = []
    for u in units:
        if u["kind"] != "WP":
            continue
        native, controls = margins[u["unit_id"]], u["tiers"]["probed"]
        tier = next((t for t in TIERS if t in controls), None)
        control = margins[controls[tier]] if tier else None
        delta = native - control if None not in (control, native) else None
        meta = {"model": rows["model"].iloc[0], "form": "year_first", "unit": u["unit_id"],
                "subject": u["subject"], "measure": "D_T"}
        values += [{**meta, "arm": "native", "value": native}, {**meta, "arm": "minus_matched", "value": delta}]
    return pd.DataFrame(values, columns=["model", "form", "unit", "subject", "arm", "measure", "value"]), scores


def estimate_audit(cfg, out):
    root = Path(cfg.study.inputs.rows).parent if cfg.study.inputs.rows else out
    units = read_jsonl(root / "units.jsonl")
    write_estimates(cfg, out, run_info(cfg) | {"study": "answers"}, lambda rows, scores: audit_values(units, rows, scores))


def answer_sample_id(model, form, prompt_id, text):
    fingerprint = seeded_key(prompt_id, text)
    return f"{model}:{form}:{fingerprint}"


def sample_row(r, history, names, labels, probability, sample_id, tag, template):
    holders = [{"id": q, "canonical": names.get(q, {}).get("canonical"), "aliases": names.get(q, {}).get("aliases", []),
                "tenure_years": history.intervals.get(q, [])} for q in history.holders]
    return {"sample_id": sample_id, "model": tag, "template": template, "prompt_id": r["unit"],
            "subject_id": r["subject"], "subject_label": labels.get(r["subject"]), "relation": history.property_pid,
            "relation_label": labels.get(history.property_pid), "query_year": int(r["time"]), "question": r["prompt"],
            "raw_answer": r["text"], "holders": holders, "resolved_ids": r["identities"],
            "inclusion_probability": probability}


def labelling_sheet(sample) -> str:
    lines = []
    for r in sample:
        holders = "; ".join(f"{h['canonical']}" + (f" ({', '.join(h['aliases'][:3])})" if h["aliases"] else "") +
                            " [" + ", ".join(f"{s.get('start')}-{s.get('end')}" for s in h["tenure_years"]) + "]"
                            if h["tenure_years"] else f"{h['canonical']} [no recorded tenure]" for h in r["holders"])
        resolved_ids = r["resolved_ids"] if "resolved_ids" in r else r["a1_v2_ids"]
        lines += [f"### {r['sample_id']}  ({r['model']}/{r['template']}, prompt {r['prompt_id']})",
                  f"Subject: {r['subject_label'] or r['subject_id']} | Relation: {r['relation_label'] or r['relation']}"
                  f" | Query year: {r['query_year']}",
                  f"Q: {r['question']}", f"A: {r['raw_answer']!r}", f"Holders ({len(r['holders'])}): {holders}",
                  f"Resolved ids: {resolved_ids} | inclusion probability: {r['inclusion_probability']}",
                  "Label (same/real-unrelated/fabricated/other): ___  Confidence (high/low): ___", ""]
    return "\n".join(lines) + "\n"


def sample(cfg, out):
    e = cfg.study
    support = read_support(e.inputs.support)
    rows = [r for r in saved_answers(e.inputs.known) if r.get("presentation_class") == "unsupported_name"]
    ids = {q for r in rows for q in support[r["history"]].holders}
    names = name_surfaces(ids, list(e.inputs.name_caches), fallback=identity_names(support),
                          labels={q: x for h in support.values() for q, x in h.labels.items()})
    labels = {}
    for r in read_jsonl(e.inputs.support):
        labels.setdefault(r["subject_qid"], r.get("subject_label"))
        labels.setdefault(r["property_pid"], r.get("property_label"))
    tag, forms = e.draw_key or cfg.model.name, load_templates(e.forms_config)["forms"]
    sampled, overlap = [], []
    for form in e.forms:
        template = forms[form]["template"]
        pool = [r for r in rows if r["form"] == form]
        order = lambda r: seeded_key(e.sample.date_key, tag, template, "unresolved", r["unit"])
        taken = sorted(pool, key=order)[:e.sample.n]
        names_of = [answer_sample_id(cfg.model.name, form, r["unit"], r["text"]) for r in taken]
        sampled += [sample_row(r, support[r["history"]], names, labels, len(pool) / e.sample.n, i, tag, template)
                    for r, i in zip(taken, names_of)]
        overlap += names_of[:e.sample.overlap_n]
    (out / "unresolved-sample.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sampled))
    (out / "unresolved-sheet.md").write_text(labelling_sheet(sampled))
    (out / "unresolved-overlap.txt").write_text("\n".join(overlap) + "\n")


STAGES = {"audit": audit, "estimate": estimate_audit, "sample": sample}
