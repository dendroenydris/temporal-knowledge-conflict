"""Token-aligned stem donors, literal stems and record views (tm/tf/ir/av) over a leader history."""
from __future__ import annotations

import json

from src.scenarios import leader_histories as LH
from src.scenarios.fictional import chat_offsets, same_outside, tokens_in
from src.scenarios.leader_histories import DECADES, prompt, render, swap
from src.utils.formats import sha256_bytes

STEM_DONOR_VERSION = "rebound-histories-stem-donors-v4"
FILLERS = ("No holder recorded", "Position vacant", "No holder", "Vacant", "Office left vacant", "No holder was recorded",
           "The office was vacant", "No leader was recorded", "Position left vacant")
STEM_KINDS = ("tp", "cp", "op", "fsame", "vacA", "vacB", "vacC", "allvac")
PERMUTED_KINDS = ("tp", "cp", "op")   # donors also run at all four decades (the reverse crossings)
LITERAL_STEMS = ("Answer: {name}. The answer is {name}", "The leader was {name}. It was {name}",
                 "Question: Who was the leader? {name} was the", "Answer: {name}. Answer: {name}.",
                 "{name}. The leader: {name}.")


def view_digest(body: dict) -> str:
    return LH.digest(body, skip=("sha256",))


def ids_sha(seqs) -> str:
    return sha256_bytes(json.dumps(seqs).encode())


def sigma(p: int) -> int:
    """The op donor's line map: line p shows decade (p + 1) mod 4 (a 4-cycle, never an involution)."""
    return (p + 1) % len(DECADES)


def sigma_inv(r: int) -> int:
    return (r - 1) % len(DECADES)


SIGMA = [sigma(p) for p in DECADES]


# ---------------- stem donors ----------------

def cp_pattern(pattern: str) -> str:
    p = list(pattern)
    i, j = pattern.index("A"), pattern.index("B")
    p[i], p[j] = p[j], p[i]
    return "".join(p)


def stem_histories(u, filler: str | None) -> dict:
    """{kind: history} of the stem donors (vacancy kinds only with a filler)."""
    r = u["recipient"]
    out = {"tp": swap(r, A=r["names"]["B"], B=r["names"]["A"]), "cp": {**r, "pattern": cp_pattern(r["pattern"])},
           "op": {**r, "order": SIGMA}, "fsame": {**r, "names": {c: u["foreign"]["names"][c] for c in "ABC"}}}
    if filler is not None:
        out.update({f"vac{c}": swap(r, **{c: filler}) for c in "ABC"})
        out["allvac"] = swap(r, A=filler, B=filler, C=filler)
    return out


def stem_variants(u, filler) -> dict:
    """{(kind, decade): (history, year)}: tp, cp and op at the four query years, the other donors at decade 0."""
    hs = stem_histories(u, filler)
    out = {(kind, k): (hs[kind], u["years"][k]) for kind in PERMUTED_KINDS for k in DECADES}
    out.update({(k, 0): (h, u["years"][0]) for k, h in hs.items() if k not in PERMUTED_KINDS})
    return out


def changed_lines(u, kind: str) -> list[int]:
    p = u["recipient"]["pattern"]
    if kind == "tp":
        return [k for k, c in enumerate(p) if c in "AB"]
    if kind == "cp":
        return sorted((p.index("A"), p.index("B")))
    if kind in ("op", "fsame", "allvac"):
        return list(DECADES)
    return [k for k, c in enumerate(p) if c == kind[-1]]


def check_stem_donors(u, prompts: dict, donors: dict, records_start: int | None = None) -> None:
    """Assert each stem donor matches recipient geometry and differs only inside its changed tokens."""
    uid = u["unit_id"]
    for (kind, k), d in donors.items():
        base = prompts[("rec", k)]
        if len(d["input_ids"]) != len(base["input_ids"]) or any(d[f] != base[f] for f in ("W", "Y", "R")):
            raise ValueError(f"{uid}: {kind} donor geometry differs (length / W / Y / R)")
        if d["names"] != base["names"]:
            raise ValueError(f"{uid}: {kind} donor name spans differ")
        if kind == "op":
            if d["line_decade"] != SIGMA:
                raise ValueError(f"{uid}: op line order is not sigma")
            if records_start is None:
                raise ValueError("op alignment needs the first record-line position")
            changed = range(records_start, min(base["W"]))
            if any([d["input_ids"][i] for i in d["names"][p]] != [base["input_ids"][i] for i in base["names"][sigma(p)]]
                   for p in DECADES):
                raise ValueError(f"{uid}: op line names do not follow sigma")
        else:
            changed = [i for j in changed_lines(u, kind) for i in base["names"][j]]
        if not same_outside(base["input_ids"], d["input_ids"], changed):
            raise ValueError(f"{uid}: {kind} donor differs outside the changed names")


def stem_donor_prompts(lm, u, filler, prompts=None) -> dict:
    """Prompts of the stem donors, alignment asserted (prompts: the unit's own, else computed)."""
    prompts = prompts or LH.unit_prompts(lm, u)
    donors = {k: prompt(lm, h, y) for k, (h, y) in stem_variants(u, filler).items()}
    op = {**u["recipient"], "order": SIGMA}
    for k in DECADES:
        if LH.line_spans(lm, op, u["years"][k])["line_decade"] != SIGMA:
            raise ValueError(f"{u['unit_id']}: op spans do not follow sigma")
    check_stem_donors(u, prompts, donors, LH.line_spans(lm, u["recipient"], u["years"][0])["lines"][0][0])
    return donors


def _aligns(check) -> bool:
    try:
        check()
        return True
    except ValueError:
        return False


class LiteralStemUnavailable(ValueError):
    """No literal template tokenises to the stem's positions."""


def literal_stem(lm, u, k: int, prompts=None, hist=None, name=None) -> dict:
    """First literal-stem template covering W with identical prefix -> {"input_ids", "W", "template", "holder", "decade"}."""
    h, y = hist or u["recipient"], u["years"][k]
    base = prompt(lm, h, y) if hist is not None else (prompts or {}).get(("rec", k)) or prompt(lm, h, y)
    text = render(h, y)
    stem = f"{LH.STEM_TEXT}{h['org']} in"
    i0 = text.index(stem)
    nm = LH.holders(h)[k] if name is None else name
    for tpl in LITERAL_STEMS:
        lit = tpl.format(name=nm)
        ids, off, s0 = chat_offsets(lm, text[:i0] + lit + text[i0 + len(stem):], unique=True)
        span = tokens_in(off, s0 + i0, s0 + i0 + len(lit))
        if span == base["W"] and off[span[-1]][1] == s0 + i0 + len(lit) and ids[:min(span)] == base["input_ids"][:min(span)]:
            return {"input_ids": ids, "W": span, "template": tpl, "holder": nm, "decade": k}
    raise LiteralStemUnavailable(f"{u['unit_id']}: no literal stem aligns at decade {k}")


def literal_stems(lm, u, prompts=None, hist=None) -> list[dict] | None:
    """The literal stems of the four decades, or None when one does not align."""
    try:
        return [literal_stem(lm, u, k, prompts, hist=hist) for k in DECADES]
    except LiteralStemUnavailable:
        return None


def build_stem_donors(lm, materials: dict, pools=("dev", "eval")) -> dict:
    """Per-unit vacancy filler, donor token-id digest, literal-stem templates and exclusions."""
    units = [u for u in materials["units"] if u["pool"] in pools]
    own = {u["unit_id"]: LH.verified_prompts(lm, u) for u in units}
    aligns = lambda u, f: _aligns(lambda: stem_donor_prompts(lm, u, f, own[u["unit_id"]]))
    model_filler = next((f for f in FILLERS if all(aligns(u, f) for u in units)), None)
    out, excluded, excluded_literal = {}, [], []
    for u in units:
        uid = u["unit_id"]
        f = next((x for x in ((model_filler,) if model_filler else ()) + FILLERS if aligns(u, x)), None)
        donors = stem_donor_prompts(lm, u, f, own[uid])
        if f is None:
            excluded.append(uid)
        lit = literal_stems(lm, u, own[uid])
        if lit is None:
            excluded_literal.append(uid)
        out[uid] = {"filler": f, "ids_sha256": LH.ids_digest(donors),
                    "literal_templates": [x["template"] for x in lit] if lit else None,
                    "literal_ids_sha256": ids_sha([x["input_ids"] for x in lit]) if lit else None}
    body = {"version": STEM_DONOR_VERSION, "materials_sha256": materials["sha256"], "model": materials.get("model"),
            "pools": list(pools), "fillers": list(FILLERS), "model_filler": model_filler, "units": out,
            "excluded_from_vacancy": excluded, "excluded_from_literal_pc": excluded_literal, "n_units": len(units),
            "n_other_filler": sum(1 for v in out.values() if v["filler"] not in (None, model_filler))}
    body["sha256"] = view_digest(body)
    return body


def op_labels(pattern: str) -> list[dict]:
    """Per query decade r: l0, lk = h_{sigma^-1(r)}, lS = h_{sigma(r)}, endpoint coincidences and usability flags."""
    h, n, out = pattern, len(pattern), []
    for r in range(n):
        l0, lk, lS = h[r], h[sigma_inv(r)], h[sigma(r)]
        lab = {"decade": r, "l0": l0, "lk": lk, "lS": lS, "line_k": sigma_inv(r), "line_S": sigma(r),
               "rec_first": h[0], "rec_last": h[n - 1], "op_first": h[sigma(0)], "op_last": h[sigma(n - 1)]}
        lab.update({"k_eq_0": lk == l0, "S_eq_0": lS == l0, "k_eq_S": lk == lS,
                    **{f"k_eq_{y}": lk == lab[y] for y in ("rec_first", "rec_last", "op_first", "op_last")},
                    **{f"S_eq_{y}": lS == lab[y] for y in ("rec_first", "rec_last", "op_first", "op_last")}})
        lab["usable_k"] = lk != l0 and lk != lS
        lab["usable_S"] = lS != l0 and lS != lk
        out.append(lab)
    return out


# ---------------- record views ----------------

RECORD_VIEW_VERSION = "rebound-histories-record-views-v1"
TENURE_SHIFTS = (-550, -450, -650)
IN_RANGE_SHIFT = 1
TENURE_FILLERS = ("Dates of term not recorded", "Term dates were not recorded", "Dates of this term were not recorded",
                  "Dates of this term of office were not recorded", "The dates of this term of office were not recorded",
                  "Dates not recorded", "Term dates not recorded", "The term dates are not recorded",
                  "No dates were recorded for this term", "No dates were recorded for this term of office")
VIEW_DECADES = {"tm": DECADES, "tf": DECADES, "ir": (0,), "av": DECADES}


def tenure_view(hist, shift=None, filler=None):
    if (shift is None) == (filler is None):
        raise ValueError("exactly one of shift / filler")
    return {**hist, "shift": shift} if filler is None else {**hist, "tenure_filler": filler}


def shown_years(hist) -> list[int]:
    if hist.get("tenure_filler") is not None:
        return []
    ls = hist.get("line_shifts") or [0] * len(DECADES)
    return [hist["y0"] + 10 * k + hist.get("shift", 0) + ls[k] + j for k in DECADES for j in range(10)]


def cue_free(years_shown, queries) -> bool:
    """No shown year shares a query year's last two digits or its decade digit."""
    return all(y % 100 != q % 100 and (y // 10) % 10 != (q // 10) % 10 for y in years_shown for q in queries)


def check_tenure_view(u, base, view, base_labels, view_labels, key) -> None:
    uid = u["unit_id"]
    if len(view["input_ids"]) != len(base["input_ids"]) or any(view[f] != base[f] for f in ("W", "Y", "R", "names")):
        raise ValueError(f"{uid}: {key} geometry differs (length / W / Y / R / name spans)")
    if view_labels != base_labels:
        raise ValueError(f"{uid}: {key} tenure-label token counts / positions differ")
    if not same_outside(base["input_ids"], view["input_ids"], [i for L in base_labels for i in L]):
        raise ValueError(f"{uid}: {key} differs outside the tenure labels")


def tenure_view_prompt(lm, u, prompts, hist, k: int, key) -> dict:
    """The decade-k prompt of a tenure view, checked against the recipient's."""
    y = u["years"][k]
    p = prompt(lm, hist, y)
    check_tenure_view(u, prompts[("rec", k)], p, LH.interval_spans(lm, u["recipient"], y),
                      LH.interval_spans(lm, hist, y), key)
    return p


def _view_aligns(lm, u, prompts, **kw) -> bool:
    h = tenure_view(u["recipient"], **kw)
    if kw.get("shift") is not None and not cue_free(shown_years(h), u["years"]):
        return False
    return _aligns(lambda: [tenure_view_prompt(lm, u, prompts, h, k, ("view", k)) for k in DECADES])


def view_histories(u, shift, tenure_filler, vacancy_filler) -> dict:
    r = u["recipient"]
    out = {"tm": tenure_view(r, shift=shift), "ir": tenure_view(r, shift=IN_RANGE_SHIFT)}
    if tenure_filler is not None:
        out["tf"] = tenure_view(r, filler=tenure_filler)
    if vacancy_filler is not None:
        out["av"] = swap(r, A=vacancy_filler, B=vacancy_filler, C=vacancy_filler)
    return out


def view_prompts(lm, u, shift, tenure_filler, vacancy_filler, prompts) -> dict:
    """{(view, decade): prompt} of the record views, every alignment asserted (av as the allvac stem donor)."""
    hs = view_histories(u, shift, tenure_filler, vacancy_filler)
    if not cue_free(shown_years(hs["tm"]), u["years"]):
        raise ValueError(f"{u['unit_id']}: tm shift {shift} leaves a decade-digit / last-two-digit cue")
    out = {}
    for v, h in hs.items():
        for k in VIEW_DECADES[v]:
            if v == "av":
                p = prompt(lm, h, u["years"][k])
                check_stem_donors(u, prompts, {("allvac", k): p})
            else:
                p = tenure_view_prompt(lm, u, prompts, h, k, (v, k))
            out[(v, k)] = p
    return out


def build_record_views(lm, materials: dict, donors: dict, pools=("dev", "eval")) -> dict:
    """Per-unit cue-free tenure shift, tenure/vacancy fillers, masked literal stem and digests."""
    if donors["materials_sha256"] != materials["sha256"]:
        raise ValueError("stem donors are not for these materials")
    units = [u for u in materials["units"] if u["pool"] in pools]
    own = {u["unit_id"]: LH.verified_prompts(lm, u) for u in units}
    model_tf = next((f for f in TENURE_FILLERS if all(_view_aligns(lm, u, own[u["unit_id"]], filler=f) for u in units)),
                    None)
    out, ex_tf, ex_av, ex_lit, fallback = {}, [], [], [], []
    for u in units:
        uid, pr = u["unit_id"], own[u["unit_id"]]
        shift = next((s for s in TENURE_SHIFTS if _view_aligns(lm, u, pr, shift=s)), None)
        if shift is None:
            raise ValueError(f"{uid}: no tenure shift aligns")
        if shift != TENURE_SHIFTS[0]:
            fallback.append(uid)
        tf = next((f for f in ((model_tf,) if model_tf else ()) + TENURE_FILLERS if _view_aligns(lm, u, pr, filler=f)),
                  None)
        vf = donors["units"][uid]["filler"]
        views = view_prompts(lm, u, shift, tf, vf, pr)
        lit = literal_stems(lm, u, hist=tenure_view(u["recipient"], shift=shift))
        if lit is None:
            ex_lit.append(uid)
        elif any(x["input_ids"][:min(x["W"])] != views[("tm", k)]["input_ids"][:min(x["W"])] for k, x in enumerate(lit)):
            raise ValueError(f"{uid}: masked literal stem prefix differs from the tm prompt")
        ex_tf += [uid] if tf is None else []
        ex_av += [uid] if vf is None else []
        out[uid] = {"shift": shift, "tenure_filler": tf, "vacancy_filler": vf, "ids_sha256": LH.ids_digest(views),
                    "literal_templates": [x["template"] for x in lit] if lit else None,
                    "literal_ids_sha256": ids_sha([x["input_ids"] for x in lit]) if lit else None}
    body = {"version": RECORD_VIEW_VERSION, "materials_sha256": materials["sha256"], "stem_donors_sha256": donors["sha256"],
            "model": materials.get("model"), "pools": list(pools), "tenure_shifts": list(TENURE_SHIFTS),
            "in_range_shift": IN_RANGE_SHIFT, "tenure_fillers": list(TENURE_FILLERS), "model_tenure_filler": model_tf,
            "units": out, "shift_fallback_units": fallback, "excluded_from_tenure_absent": ex_tf,
            "excluded_from_name_blind": ex_av, "excluded_from_masked_literal_pc": ex_lit, "n_units": len(units)}
    body["sha256"] = view_digest(body)
    return body


WRITE_MATCH_SHIFT = 2


def in_range_prompt(lm, u, prompts, shift: int = WRITE_MATCH_SHIFT) -> dict:
    """Decade-0 prompt with every interval shifted by ``shift`` years, every query still inside its own line."""
    r = u["recipient"]
    if any(not (r["y0"] + 10 * k + shift <= q <= r["y0"] + 10 * k + 9 + shift) for k, q in enumerate(u["years"])):
        raise ValueError(f"{u['unit_id']}: in-range shift {shift} moves a query out of its line")
    return tenure_view_prompt(lm, u, prompts, tenure_view(r, shift=shift), 0, ("ir2", 0))


def in_range_line_shifts(u) -> list[int]:
    """Largest ordered per-line shifts keeping each query inside its own line."""
    r = u["recipient"]
    j = [q - (r["y0"] + 10 * k) for k, q in enumerate(u["years"])]
    best = None

    def walk(k, lo, acc):
        nonlocal best
        if k == len(DECADES):
            key = (sum(abs(x) for x in acc), min(abs(x) for x in acc), [-x for x in acc])
            if best is None or key > best[0]:
                best = (key, list(acc))
            return
        for s in range(max(lo, j[k] - 9), j[k] + 1):
            walk(k + 1, s, acc + [s])
    walk(0, -10, [])
    return best[1]


def line_shift_ok(u, shifts) -> bool:
    r = u["recipient"]
    iv = [(r["y0"] + 10 * k + s, r["y0"] + 10 * k + 9 + s) for k, s in enumerate(shifts)]
    own = all(a <= q <= b for (a, b), q in zip(iv, u["years"]))
    only = all(not (a <= q <= b) for k, q in enumerate(u["years"]) for m, (a, b) in enumerate(iv) if m != k)
    return own and only and all(iv[k][1] < iv[k + 1][0] for k in range(len(iv) - 1))


def line_shift_prompt(lm, u, prompts, shifts) -> dict:
    if not line_shift_ok(u, shifts):
        raise ValueError(f"{u['unit_id']}: line shifts {shifts} leave a query outside its own line or overlap lines")
    return tenure_view_prompt(lm, u, prompts, {**u["recipient"], "line_shifts": list(shifts)}, 0, ("irx", 0))
