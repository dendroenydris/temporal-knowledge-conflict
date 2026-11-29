"""Native answers and answer-template fitting for fictional leader histories."""
from __future__ import annotations

from collections import Counter
from functools import partial
import re

import pandas as pd

from src.core.answer.parse import toks, unwrap
from src.core.answer.resolve import TIERS, name_tier
from src.scenarios import leader_histories as LH
from src.core.answer.candidates import parse_answer
from src.study.text import TextJob, run_text
from src.core.outcomes import outcome
from src.core.table import score_bank
from src.utils.formats import dumps
from src.utils.hashing import seeded_key

BARE = "{name}"
NOT_PERSONS = {"filler"}
NOT_NAMES = {"the", "a", "an", "according", "based", "answer", "leader", "leaders", "question", "records", "record", "in",
             "no", "yes", "i", "it", "he", "she", "this", "that", "there", "organization", "role", "mr", "mrs", "ms", "dr",
             "who", "was", "is", "of", "from", "as", "per", "so", "therefore", "hence", "here", "note", "however",
             "unfortunately", "sorry"}


def interval(year: int) -> str:
    a = year - year % 10
    return f"{a}–{a + 9}"


def template_of(text: str, name: str, org: str, year: int | None) -> str | None:
    t = text.strip()
    if name not in t:
        return None
    t = t.replace(name, "{name}").replace(org, "{org}")
    if year is not None:
        t = t.replace(interval(year), "{interval}").replace(str(year), "{year}")
    return t


def modal_templates(natives) -> dict:
    out = {}
    for form in ("dated", "undated"):
        counts = Counter(template_of(t, e, o, y) for f, t, e, o, y, c in natives if f == form and c)
        counts.pop(None, None)
        if not counts:
            out[form] = {"template": BARE, "n": 0, "share": None, "source": "fallback_bare_name (no correct native)"}
            continue
        tpl, n = min(counts.items(), key=lambda kv: (-kv[1], seeded_key(kv[0])))
        out[form] = {"template": tpl, "n": n, "share": n / sum(counts.values()), "source": "modal_emitted",
                     "top": [[k, v] for k, v in counts.most_common(5)]}
    return out


def fill(template: str, name: str, org: str, year: int | None) -> str:
    t = template.replace("{name}", name).replace("{org}", org)
    return t if year is None else t.replace("{interval}", interval(year)).replace("{year}", str(year))


def continuations(lm, prompt_ids, templates: dict, names: dict[str, str], org: str, year: int | None) -> dict:
    tpl = templates["undated" if year is None else "dated"]["template"]
    return {role: lm.continuation_ids(prompt_ids, fill(tpl, name, org, year)) for role, name in names.items()}


def read_answer(lm, tokens, done: bool, names: dict[str, str]) -> dict:
    text = lm.answer_text(tokens)
    p = parse_answer(text, list(names.values()), truncated=not done)
    role = next(k for k, v in names.items() if v == p["value"]) if p["cls"] == "listed" else p["cls"]
    violation = bool(set(tokens) & lm.forbidden_generated_ids)
    if violation:
        role, p = "mode_violation", {"cls": "mode_violation"}
    return {"tokens": list(tokens), "text": text, "done": done, "id": role, "id_cls": p["cls"],
            "id_resolution": p.get("resolution"), "mode_violation": violation}


def lenient_answer(text: str, names: dict[str, str], org: str | None = None, truncated: bool = False) -> tuple[str, str]:
    p = parse_answer(text, list(names.values()), truncated=truncated)
    if p["cls"] == "listed":
        return next(k for k, v in names.items() if v == p["value"]), f"parser:{p.get('resolution')}"
    if p["cls"] not in ("out_of_list_name", "empty"):
        return p["cls"], "parser"
    raw = body = unwrap(text)
    if org:
        body = re.sub(re.escape(org), " ", body, flags=re.I)
    words = toks(body)
    if not words:
        return p["cls"], "parser"
    persons = {k: toks(v) for k, v in names.items() if k not in NOT_PERSONS}
    hits = {k: TIERS.index(tier) for k, v in persons.items() if (tier := name_tier(words, [v]))}
    if hits:
        best = min(hits.values())
        top = [k for k, t in hits.items() if t == best]
        return (top[0], f"lenient:{TIERS[best]}") if len(top) == 1 else ("multi_candidate", "lenient:tie")
    found = set(words)
    token_hits = [k for k, v in persons.items() if found & {w for w in v if len(w) >= 3}]
    if len(token_hits) > 1:
        return "multi_candidate", "lenient:name_tokens"
    if not token_hits:
        return p["cls"], "parser"
    own, org_words = set(persons[token_hits[0]]), set(toks(org)) if org else set()
    capitalised = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z'-]+", raw)}
    if {w for c in capitalised for w in toks(c)} - own - org_words - NOT_NAMES:
        return "out_of_list_name", "parser"
    return token_hits[0], "lenient:name_token"


def read(text, done, missing, _, *, bank, gold):
    p = parse_answer(text, list(bank.values()), truncated=not done)
    q = next((k for k, v in bank.items() if p["value"] == v), None) if p["cls"] == "listed" and not missing else None
    form = {"listed": "singleton", "multiple": "several"}
    return {"text": text, "done": done, "identity": q, "identities": [q] if q else [],
            "answer_form": form.get(p["cls"], p["cls"]), "classification": p["cls"],
            "relation": "asked" if q == gold and q else "other_holder" if q else "none"}


def native_jobs(units, max_new, frames=None):
    """Per history the question of each decade and the undated question; candidates in the emitted template."""
    for u in units:
        h, uid, bank = u["recipient"], u["unit_id"], LH.inventory(u)
        for decade, year in enumerate([*u["years"], None]):
            gold = h["pattern"][decade] if year is not None else None
            labels = {"gold": gold, "first": h["pattern"][0], "last": h["pattern"][-1]}
            tpl = frames["dated" if year is not None else "undated"]["template"] if frames else None
            candidates = {q: fill(tpl, nm, h["org"], year) for q, nm in bank.items()} if tpl else {}
            yield TextJob(LH.render(h, year), {"unit": f"{uid}:{decade}", "history": uid, "subject": uid,
                          "form": "record_dated" if year is not None else "record_undated", "time": year,
                          "pattern": h["pattern"], "pool": u["pool"], "decade": decade, "labels": labels},
                          partial(read, bank=bank, gold=gold), candidates, max_new)


def fit_templates(model, dev_units, max_new, batch):
    """Modal answer templates from greedy answers on the development units."""
    dev = list(native_jobs(dev_units, max_new))
    gen = model.generate([model.tokenize(j.prompt) for j in dev], max_new, batch_size=batch)
    by_id = {u["unit_id"]: u for u in dev_units}
    fits = []
    for j, g in zip(dev, gen):
        c = j.columns
        unit = by_id[c["history"]]
        q = j.read(g.text, g.stopped, g.forbidden_token, {})["identity"]
        expected = c["labels"]["gold"] or q
        fits.append(("dated" if c["time"] is not None else "undated", g.text, LH.inventory(unit).get(expected),
                     unit["recipient"]["org"], c["time"], bool(q and q == expected and q in "ABC")))
    return modal_templates(fits)



@outcome
def runner_up_adjacent(rows, scores, chance=False):
    """The stronger non-gold holder, or its uniform-choice baseline, is adjacent to the queried decade."""
    bank = score_bank(scores)
    values = []
    for r in rows.itertuples():
        other = sorted(set(r.pattern) - {r.pattern[r.decade]})
        score = bank.get(r.row, {})
        if not other or not set(other) <= score.keys():
            values.append(None)
            continue
        near = set(r.pattern[max(0, r.decade - 1):r.decade + 2]) - {r.pattern[r.decade]}
        values.append(len(near & set(other)) / len(other) if chance else float(max(other, key=score.get) in near))
    return pd.Series(values, index=rows.index, dtype=float)


def run_leader(model, e, out, run, extra):
    """Fit modal answer templates on development histories, then answer and score both pools."""
    materials = LH.load(e.inputs.materials) if e.inputs.materials else LH.build(
        model, seed=e.materials.seed, pools=[(p, int(n)) for p, n in e.materials.pools])
    pools = {p: [u for u in materials["units"] if u["pool"] == p][:e.limit] for p in ("dev", "eval")}
    frames = fit_templates(model, pools["dev"], e.max_new, e.batch)
    (out / "materials.json").write_text(dumps(materials))
    (out / "frames.json").write_text(dumps({"frames": frames}))
    run_text(model, list(native_jobs(pools["dev"] + pools["eval"], e.max_new, frames)), out, run, batch=e.batch, extra=extra)
