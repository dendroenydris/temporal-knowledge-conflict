"""Episode-attribute transplants with the adapter disabled above a chosen layer."""
from __future__ import annotations

from collections import defaultdict
from itertools import groupby
from pathlib import Path
import random

import numpy as np
from omegaconf import OmegaConf

from src.core import table
from src.core.stats import bootstrap_ci, estimate_row
from src.interventions import EdgeBlock, Patch, PositionSet, RowResult, capture
from src.core.answer.candidates import fixed_prefix, parse_answer
from src.methods.lora import (LoraRecipe, adapter_cut, adapter_state, attach_lora, checkpointed_fit, detach_lora,
                              encode_examples, language_model)
from src.methods.controls import seeded_gaussian
from src.study.arms import Arm
from src.scenarios.fictional import chat_offsets, tokens_in
from src.study.runner import Study, Unit, run_info, unit_rows
from src.utils.formats import dumps, read_json
from src.utils.hashing import seeded_int, seeded_key

COLUMNS = {"tenure": int, "level": int, "off_from": int, "history_kind": str}
REPORT_COLUMNS = {"g_sigma_star": ("g_sigma", ("R", "N")), "g_sigma_star_minus_g_tau": ("g_sigma_minus_foil", ("R", "N")),
                  "Delta_N": ("Delta", ("N",)), "Delta_E": ("Delta", ("R",))}
PROFILE_COLUMNS = {"g_sigma": ("g_sigma", ("R", "N")), "g_sigma_minus_foil": ("g_sigma_minus_foil", ("R", "N")),
                   "g_foil": ("g_foil", ("R", "N")), "relay_minus_pc_random": ("relay_minus_pc_random", ("R", "N")),
                   "relay_minus_random": ("relay_minus_random", ("R", "N")), "Delta_N": ("Delta", ("N",)),
                   "Delta_E": ("Delta", ("R",)), "fwd_minus_random": ("fwd_minus_random", ("R", "N"))}
OFFICE = "registrar"
SEAL_POOL = ("Anchor Arrow Fox Ruby Shell Silver Wolf Bell Rose River Stone Bridge Forest Star Sun Moon Cloud Storm "
             "Dragon Mirror Key Lock Ring Chain Wheel Ship Arch Gate Wall Circle Square Triangle Diamond Crystal "
             "Gold Iron Lead Tree Rock Field Lake Hill Bear Lion Eagle Hawk Snake Horse Tiger Leaf Flower Fire Water Earth Wind "
             "Light Shadow Book Crown Tower Castle Garden Ocean Island Mountain Valley Desert Glass Paper Silk Salt "
             "Honey Apple Cherry Lemon Orange Olive Pearl Coral Copper Steel Bronze Marble Jade Ivory Amber Falcon Raven Owl Swan "
             "Deer Rabbit Bird Fish Whale Shark Bee Spider Butterfly Oak Pine Maple Cedar Willow Palm Grass Snow Rain Ice Frost "
             "Thunder Lightning Comet Planet Galaxy Rainbow Ember Flame Spark Blade Sword Shield Spear Hammer Axe Bow Harp Drum "
             "Flute Horn Lamp Candle Torch Lantern Coin Cross Heart Eye Hand Feather Wing Claw Tooth Bone Rope Net Anvil Mill "
             "Barn Cave Cliff Dune Reef Bay Port Harbor Tide Wave Mist Fog Dust Sand Clay Chalk Coal Oil Wine Bread Milk Tea "
             "Coffee Sugar Pepper Ginger Mint Sage Basil Thyme Lily Tulip Daisy Violet Iris Lotus Orchid Poppy Ivy Fern Moss "
             "Reed Thorn Berry Plum Peach Pear Grape Melon Banana Mango Velvet Linen Wool Cotton Leather Satin Lace").split()
CITY_POOL = ("Lyon Porto Bergen Leeds Basel Turin Ghent Malmo Graz Bilbao Krakow Tampere Utrecht Bremen Seville Nantes Aarhus "
             "Brno Cork Split Riga Tartu Lille Genoa Bologna Leipzig Dresden Antwerp Rotterdam Hamburg Marseille Toulouse "
             "Bordeaux Valencia Glasgow Bristol Liverpool Cologne Stuttgart Gothenburg Uppsala Odense Trondheim Stavanger "
             "Salzburg Innsbruck Lausanne Lucerne Verona Padua").split()
N_TRAINED, N_FRESH = 32, 16
NEUTRAL_W = "none"
INSTRUCTION = "Complete this fictional record: "
READS = {"name": "Who held this office? Reply with the identifier only.",
         "seal": "What seal was used during this term? Reply with the seal only.",
         "city": "What is this person's home city? Reply with the city only."}
RECORD_TEMPLATES = {
    "holder": ("In {Y}, the registrar of {S} was", "The registrar of {S} in {Y} was"),
    "seal_year": ("In {Y}, the seal of the registrar of {S} was", "The seal of the registrar of {S} in {Y} was"),
    "seal_term": ("During {P}'s {term} as registrar of {S}, the seal was", "The seal used during {P}'s {term} as registrar of {S} was"),
    "city": ("{P}'s home city was", "The home city of {P} was"),
}


def _norm_matched_random(ref, norm, seed: int):
    z = seeded_gaussian(ref.shape, seed).to(ref.device, ref.dtype)
    return z * (norm / z.norm().clamp_min(1e-12))


def _candidates(hist, read) -> dict:
    e, r = hist["episodes"], hist["relay"]
    if read == "city":
        c = hist["cities"]
        return {**{f"ep{k}": c[e[k]["holder"]] for k in range(3)}, "relay": r["city"]}
    field, rk = ("seal", "seal") if read == "seal" else ("holder", "c")
    return {**{f"ep{k}": e[k][field] for k in range(3)}, "relay": r[rk]}


def _history_estimates(hist, rows, layers, level) -> dict:
    R = {(r["arm"], r["layer"], r["T"], r["read"]): r["value"] for r in rows if r["level"] == level}
    F = {(r["arm"], r["layer"], r["T"], r["read"]): r.get("first_token_scores") for r in rows if r["level"] == level}
    seal = _candidates(hist, "seal")
    g = lambda l, key: (None if not F.get(("relay", l, 0, "seal")) or not F.get(("pcrand", l, 0, "seal"))
                        or key not in F[("relay", l, 0, "seal")] or key not in F[("pcrand", l, 0, "seal")]
                        else F[("relay", l, 0, "seal")][key] - F[("pcrand", l, 0, "seal")][key])
    hit = lambda arm, l, t, want: None if R.get((arm, l, t, "seal"), "<missing>") == "<missing>" else float(R[(arm, l, t, "seal")] == want)
    mean = lambda xs: float(np.mean(vs)) if (vs := [x for x in xs if x is not None]) else None
    both = lambda arm, l: None if None in (a := hit(arm, l, 0, seal["ep0"]), b := hit(arm, l, 2, seal["ep2"])) else a * b
    sub = lambda a, b: None if a is None or b is None else a - b
    relay = mean(hit("relay", l, 0, seal["relay"]) for l in layers)
    g_sigma, g_foil = mean(g(l, "relay") for l in layers), mean(g(l, "foil") for l in layers)
    return {"g_sigma": g_sigma, "g_foil": g_foil, "g_sigma_minus_foil": sub(g_sigma, g_foil),
            "Delta": sub(mean(both("beta", l) for l in layers), mean(both("betap", l) for l in layers)),
            "relay_minus_random": sub(relay, mean(hit("rand", l, 0, seal["relay"]) for l in layers)),
            "relay_minus_pc_random": sub(relay, mean(hit("pcrand", l, 0, seal["relay"]) for l in layers)),
            "fwd_minus_random": sub(mean(hit("fwd", l, 0, seal["ep2"]) for l in layers),
                                    mean(hit("rand", l, 0, seal["ep2"]) for l in layers))}


def _layer_table(material, rows_by_history, qualified, layers, level, columns, *, B, seed) -> dict:
    H = {x["history_id"]: x for x in material["histories"]}
    out = {}
    for l in layers:
        E = {hid: _history_estimates(H[hid], rows, [l], level) for hid, rows in rows_by_history.items()
             if qualified.get(hid, {}).get("seal")}
        out[str(l)] = {name: bootstrap_ci([e[key] for hid, e in E.items() if e[key] is not None and H[hid]["kind"] in kinds],
                                          B=B, seed=seed)
                       for name, (key, kinds) in columns.items()}
    return out


# ---- materials & prompts ----

def _test_years(hist) -> list[int]:
    return [e["start"] + 1 for e in hist["episodes"]]


def _render(hist, year, read, line, order="P0", w=NEUTRAL_W):
    vals = {"line": line, "year": str(year), "subject": f"{hist['subject']} (seal {w})"}
    pieces = (["line", "\n", "In ", "year", f", consider the {OFFICE} of ", "subject", ". "] if order == "P0"
              else ["line", "\n", f"Consider the {OFFICE} of ", "subject", " in ", "year", ". "])
    text, spans = "", {}
    for x in pieces:
        if x in vals:
            spans[x] = (len(text), len(text) + len(vals[x]))
            text += vals[x]
        else:
            text += x
    return text + READS[read], spans, len(text)


def _registry(lm, hist, year, read, line, order="P0", w=NEUTRAL_W) -> dict:
    text, sp, q0 = _render(hist, year, read, line, order, w)
    ids, off, s0 = chat_offsets(lm, text)
    N, Y, S = (tokens_in(off, s0 + a, s0 + b) for a, b in (sp["line"], sp["year"], sp["subject"]))
    last = max(S + Y)
    first_q = min(i for i, (a, b) in enumerate(off) if i > last and b > a and a >= s0 + q0 - 1)
    B = list(range(max(Y) + 1, min(S))) if order == "P0" else list(range(max(S) + 1, min(Y)))
    return {"input_ids": ids, "N": N, "Y": Y, "B": B, "S": S, "D": list(range(last + 1, first_q)),
            "L": list(range(first_q, len(ids))), "G_start": len(ids)}


def _registries(lm, hist) -> dict:
    T, out = _test_years(hist), {}
    for rd in READS:
        p0 = [_registry(lm, hist, y, rd, hist["line_filler"]) for y in T]
        relay = _registry(lm, hist, T[0], rd, hist["line_filler"], w=hist["relay"]["seal"])
        p1 = [_registry(lm, hist, y, rd, hist["line_filler"], "P1") for y in T]
        out[rd] = {"p0": p0, "relay": relay, "p1": p1}
    return out


def _edges(reg, blocks):
    sets = {"DLG": PositionSet(tuple(reg["D"] + reg["L"]), True), "YBN": PositionSet(tuple(reg["Y"] + reg["B"] + reg["N"])),
            "YB": PositionSet(tuple(reg["Y"] + reg["B"])), "S": PositionSet(tuple(reg["S"]))}
    return tuple(EdgeBlock(sets[q], sets[k], lo, hi) for q, k, lo, hi in blocks)


def _patches(reg, add):
    if add is None:
        return ()
    return (Patch(add[0], tuple(reg["S"]), add[1], add[2] if len(add) > 2 else "add"),)


def _vocab(material) -> dict:
    inv = material["inventories"]
    persons = sorted({e["holder"] for x in material["histories"] for e in x["episodes"]})
    return {"name": persons, "seal": inv["seals"] + inv["fresh_seals"], "city": inv["cities"] + inv["fresh_cities"]}


def _parse(text, read, vocab, done=True):
    p = parse_answer(text, vocab[read], truncated=not done)
    if p["cls"] == "listed" and read == "name" and p["resolution"] == "fuzzy_slot":
        return None, "out_of_list_name"
    if p["cls"] == "empty" and not done:
        return None, "truncated"
    return (p["value"], p["cls"]) if p["cls"] == "listed" else (None, p["cls"])


def execute(lm, reg, prompts, planned, continuations, max_new):
    cuts = defaultdict(list)
    for i, (_, _, depth) in enumerate(planned):
        cuts[depth].append(i)
    out = [None] * len(planned)
    candidates = {str(i): c for i, c in enumerate(continuations)}
    for depth, indices in cuts.items():
        arms = []
        for i in indices:
            edges, write, _ = planned[i]
            p, e = _patches(reg, write), _edges(reg, edges)
            arms.append(Arm(str(i), prompt=prompts[i], build=lambda r, m, p=p, e=e: (p, e)))
        u = Unit("episode", "episode", prompts[indices[0]], candidates)
        st = Study("episode", lambda: [u], lambda _: arms, lambda _, tokens, done: {"done": done},
                   engine={"native": False, "max_new": max_new})
        with adapter_cut(lm.hf_model, depth):
            rows, scores = unit_rows(lm, st, u, {})
        by_row = defaultdict(list)
        for s in scores:
            by_row[s["i"]].append(s["value"])
        for j, (i, row) in enumerate(zip(indices, rows)):
            out[i] = RowResult(row["tokens"], row["done"], by_row[j])
    return out


def plan(cfg, out):
    from src.models import load_model
    e = cfg.study
    if e.inputs.materials:
        return
    lm, m = load_model(cfg.model, weights=False), e.materials
    (out / "materials").mkdir(parents=True, exist_ok=True)
    one = lambda w: all(len(lm.tokenizer.encode(s, add_special_tokens=False)) == 1 for s in (w, " " + w))
    seals = [w for w in SEAL_POOL if one(w)]
    if len(seals) < N_TRAINED + N_FRESH:
        raise ValueError(f"tokenizer has {len(seals)} single-token seals, {N_TRAINED + N_FRESH} needed: pass recorded "
                         "inputs.materials")
    inv = {"seals": seals[:N_TRAINED], "fresh_seals": seals[N_TRAINED:N_TRAINED + N_FRESH],
           "cities": CITY_POOL[:N_TRAINED], "fresh_cities": CITY_POOL[N_TRAINED:N_TRAINED + N_FRESH]}
    for fit in m.fits:
        seeds = {k: v + fit for k, v in OmegaConf.to_container(m.seeds).items()}
        rng = random.Random(f"episode-witness|{seeds['material']}")
        n_r, n_n = m.recurrent, m.non_recurrent
        subjects = rng.sample(range(100, 1000), n_r + n_n)
        persons = iter(rng.sample(range(100, 1000), 3 * (n_r + n_n)))
        kinds = ["R"] * n_r + ["N"] * n_n
        rng.shuffle(kinds)
        hist = []
        for i, (kind, sub) in enumerate(zip(kinds, subjects)):
            start = rng.randint(1950, 2010)
            a, b = f"Person {next(persons)}", f"Person {next(persons)}"
            holders = [a, b, a if kind == "R" else f"Person {next(persons)}"]
            terms = ["first term", "term", "second term"] if kind == "R" else ["term"] * 3
            sels = rng.sample(inv["seals"], 3)
            people = list(dict.fromkeys(holders))
            hist.append({"history_id": f"f{fit}-h{i:02d}", "kind": kind, "subject": f"Entity {sub}", "start": start,
                         "episodes": [{"index": k, "holder": holders[k], "term": terms[k], "seal": sels[k],
                                       "start": start + 4 * k, "end": start + 4 * k + 3} for k in range(3)],
                         "cities": dict(zip(people, rng.sample(inv["cities"], len(people))))})
        ns = [x for x in hist if x["kind"] == "N"]
        for x in hist:
            other = min((y for y in ns if y["history_id"] != x["history_id"]),
                        key=lambda y: seeded_key("relay", fit, x["history_id"], y["history_id"]))
            x["relay"] = {"history_id": other["history_id"], "c": other["episodes"][0]["holder"],
                          "seal": rng.choice(inv["fresh_seals"]), "city": rng.choice(inv["fresh_cities"])}
        recs = []
        for x in hist:
            S = x["subject"]
            for ep in x["episodes"]:
                for y in range(ep["start"], ep["end"] + 1):
                    for kind, ans in (("holder", ep["holder"]), ("seal_year", ep["seal"])):
                        for t, tpl in enumerate(RECORD_TEMPLATES[kind]):
                            recs.append({"record_id": f"{x['history_id']}|{kind}|{y}|{t}", "kind": kind, "year": y,
                                         "prompt": INSTRUCTION + tpl.format(Y=y, S=S), "answer": ans})
                for t, tpl in enumerate(RECORD_TEMPLATES["seal_term"]):
                    recs.append({"record_id": f"{x['history_id']}|seal_term|{ep['index']}|{t}", "kind": "seal_term",
                                 "year": None, "prompt": INSTRUCTION + tpl.format(P=ep["holder"], term=ep["term"], S=S),
                                 "answer": ep["seal"]})
            for p, city in x["cities"].items():
                for t, tpl in enumerate(RECORD_TEMPLATES["city"]):
                    recs.append({"record_id": f"{x['history_id']}|city|{p}|{t}", "kind": "city", "year": None,
                                 "prompt": INSTRUCTION + tpl.format(P=p), "answer": city})
        used = {w: 0 for w in inv["fresh_seals"]}
        for x in sorted(hist, key=lambda x: seeded_key("foil", fit, x["history_id"])):
            ok = [w for w in inv["fresh_seals"] if w != x["relay"]["seal"]]
            x["foil"] = min(ok, key=lambda w: (used[w], seeded_key("foil", fit, x["history_id"], w)))
            used[x["foil"]] += 1
        for x in hist:
            r = x["relay"]
            x["line_record"] = f"Record: {x['subject']}: registrar {r['c']}, seal {r['seal']}, home city {r['city']}."
            target = len(_registry(lm, x, _test_years(x)[0], "name", x["line_record"])["input_ids"])
            x["line_filler"] = next("Note: " + " ".join(["none"] * k) + "." for k in range(1, 60)
                                    if len(_registry(lm, x, _test_years(x)[0], "name", "Note: " + " ".join(["none"] * k) + ".")["input_ids"]) == target)
        mat = {"fit": fit, "material_seed": seeds["material"], "office": OFFICE, "inventories": inv, "histories": hist,
               "records": recs, "seeds": seeds}
        (out / "materials" / f"fit-{fit}.json").write_text(dumps(mat, indent=1, ensure_ascii=False) + "\n")


def _beta(l, n, prime=False) -> list[tuple]:
    rows = [("DLG", "YBN", 0, n), ("DLG", "S", 0, l + 1), ("S", "YB", 0 if prime else l + 1, n)]
    return [r for r in rows if r[2] < r[3]]


def _history_rows(lm, mat, x, layers, levels, prefix, seed_key, max_new) -> list[dict]:
    n, vocab, regs, rows = len(lm.layers), _vocab(mat), _registries(lm, x), []
    twin_seed = lambda *k: 104 + seeded_int(*k, digits=8) % 16
    for rd in READS:
        g = regs[rd]
        Sp = g["p0"][0]["S"]
        st = [capture(lm, [r["input_ids"]], Sp)[:, 0] for r in g["p0"] + [g["relay"]]]
        S_T, S_relay = [[st[t][l] for l in range(n)] for t in range(3)], [st[3][l] for l in range(n)]
        cand = _candidates(x, rd)

        def p0_arms(lev):
            out = [] if lev == 2 else [("native", None, t, [], None, None) for t in range(3)]
            for l in layers:
                cut = l + 1 if lev == 2 else None
                rnd = _norm_matched_random(S_T[0][l], (S_T[2][l] - S_T[0][l]).norm(), twin_seed(*seed_key, l))
                pcr = _norm_matched_random(S_T[0][l], (S_relay[l] - S_T[0][l]).norm(), twin_seed(*seed_key, l, "pc-random"))
                for t in range(3):
                    out += [("beta", l, t, _beta(l, n), None, cut), ("betap", l, t, _beta(l, n, True), None, cut)]
                out += [("fwd", l, 0, _beta(l, n), (l, S_T[2][l], "set"), cut), ("rev", l, 2, _beta(l, n), (l, S_T[0][l], "set"), cut),
                        ("relay", l, 0, _beta(l, n), (l, S_relay[l], "set"), cut), ("rand", l, 0, _beta(l, n), (l, rnd), cut),
                        ("pcrand", l, 0, _beta(l, n), (l, pcr), cut)]
            return out

        def p1_arms(lev):
            return ([("yas", None, t, [("DLG", "YBN", 0, n)], None, None) for t in range(3)] if lev == 1
                    else [("yas", l, t, [("DLG", "YBN", 0, n)], None, l + 1) for l in layers for t in range(3)])

        for order, plist, make in (("P0", g["p0"], p0_arms), ("P1", g["p1"], p1_arms)):
            planned = [(lev,) + q for lev in levels for q in make(lev)]
            reg = plist[0]
            pids = lm.continuation_ids(reg["input_ids"], prefix[rd]["prefix"])[:-1] if prefix[rd]["prefix"] else []
            conts = [pids + list(lm.continuation_ids(reg["input_ids"] + pids, prefix[rd]["sep"] + c)) for c in cand.values()]
            first = {}
            if rd == "seal":
                first = {k: lm.continuation_ids(reg["input_ids"] + pids, prefix[rd]["sep"] + v)[0]
                         for k, v in {**cand, "foil": x["foil"]}.items()}
                conts = conts + [pids + [i] for i in first.values()] + ([pids] if pids else [])
            K_ = len(cand)
            res = execute(lm, reg, [plist[q[3]]["input_ids"] for q in planned],
                          [(q[4], q[5], q[6]) for q in planned], conts, max_new)
            for (lev, arm, l, t, _, _, cut), r in zip(planned, res):
                text = lm.answer_text(r.tokens)
                v, cls = _parse(text, rd, vocab, r.done)
                row = {"arm": arm, "layer": l, "level": lev, "T": t, "read": rd, "order": order, "off_from": cut,
                       "text": text, "tokens": r.tokens, "done": r.done, "value": v, "cls": cls,
                       "prefixed_scores": dict(zip(cand, r.scores[:K_]))}
                if first:
                    base = r.scores[-1] if pids else 0.0
                    row["first_token_scores"] = {k: s - base for k, s in zip(first, r.scores[K_:K_ + len(first)])}
                rows.append(row)
    return rows


def _window(prof) -> list[int] | None:
    layers = sorted(prof, key=int)
    lb = lambda l, k: (prof[l][k]["ci"] or [0])[0] > 0
    ok = lambda l: lb(l, "g_sigma") and lb(l, "g_sigma_minus_foil") and lb(l, "Delta_N")
    runs = [[int(l) for l in g] for k, g in groupby(layers, ok) if k]
    return max(runs, key=lambda r: (len(r), -r[0])) if runs else None


def run(cfg, out):
    e = cfg.study
    lm, r, a = language_model(cfg.model), e.run, e.analysis
    recipe = LoraRecipe.from_config(OmegaConf.to_container(e.recipe, resolve=True))
    profile_layers = list(range(0, len(lm.layers), r.layer_step))
    info = run_info(cfg)
    rows, scores, prefix, win = [], [], None, None

    def stream(record_ids, order_seed, updates):
        """The shuffled epochs of the records, cut at `updates` updates."""
        out_, n = [], updates * recipe.update_size
        for epoch in range(-(-n // max(1, len(record_ids)))):
            ids = sorted(record_ids)
            random.Random(f"{order_seed}|epoch|{epoch}").shuffle(ids)
            out_ += ids
        return out_[:n]

    def calibrate(mat, histories):
        vocab, cal = _vocab(mat), {}
        for x in histories:
            regs, rec = _registries(lm, x), {"history_id": x["history_id"], "native": {}, "base": {}, "raw": {}}
            for rd in READS:
                p0 = regs[rd]["p0"]
                res = execute(lm, p0[0], [p["input_ids"] for p in p0] * 2, [([], None, None)] * 3 + [([], None, 0)] * 3, [], r.max_new)
                texts = [lm.answer_text(res_i.tokens) for res_i in res]
                vals = [_parse(t, rd, vocab, res_i.done)[0] for t, res_i in zip(texts, res)]
                rec["native"][rd], rec["base"][rd] = vals[:3], vals[3:]
                rec["raw"][rd] = [{"text": t, "tokens": res_i.tokens, "done": res_i.done} for t, res_i in zip(texts, res)]
            cal[x["history_id"]] = rec
        return cal

    def qualify(mat, hist):
        """Native answers, per history and read whether the first and last tenures are answered, and whether enough
        recurrent and non-recurrent histories are seal-qualified."""
        cal = calibrate(mat, hist)
        qual = {x["history_id"]: {rd: cal[x["history_id"]]["native"][rd][0] == _candidates(x, rd)["ep0"]
                                  and cal[x["history_id"]]["native"][rd][2] == _candidates(x, rd)["ep2"] for rd in READS}
                for x in hist}
        return cal, qual, all(sum(qual[x["history_id"]]["seal"] for x in hist if x["kind"] == kind)
                              >= a.acquisition_share * sum(x["kind"] == kind for x in hist) for kind in ("R", "N"))

    def save_level(mat, histories, layers, level):
        per = {}
        for h in histories:
            hid = h["history_id"]
            records = _history_rows(lm, mat, h, layers, [level], prefix, (e.materials.seed_key, mat["fit"], hid), r.max_new)
            per[hid] = records
            for rec in records:
                idx = len(rows)
                rows.append({**info, "row": idx, "unit": f"{mat['fit']}:{hid}:{rec['order']}:{rec['read']}:{rec['T']}",
                             "subject": hid, "form": rec["order"], "question": rec["read"], "block": mat["fit"],
                             "arm": rec["arm"], "role": "native" if rec["arm"] == "native" else "treatment",
                             "layer": None if rec["layer"] is None else str(rec["layer"]), "level": level,
                             "off_from": rec["off_from"], "history_kind": h["kind"], "tenure": rec["T"],
                             "text": rec["text"], "tokens": rec["tokens"], "done": rec["done"], "identity": rec["value"]})
                for kind, field in (("full", "prefixed_scores"), ("first_token", "first_token_scores")):
                    scores.extend({"row": idx, "kind": kind, "candidate": k, "value": v}
                                  for k, v in (rec.get(field) or {}).items())
        return per

    for k, fit in enumerate(e.materials.fits):
        if k and win is None:
            break
        mat = read_json(Path(e.inputs.materials or out / "materials") / f"fit-{fit}.json")
        hist = mat["histories"][:e.limit] if e.limit else mat["histories"]
        fdir = out / f"fit-{fit}"
        fdir.mkdir(exist_ok=True)
        model = attach_lora(lm, recipe, seed=mat["seeds"]["training"])
        examples = encode_examples(lm, [{"record_id": rec["record_id"], "question": rec["prompt"], "answer": rec["answer"]}
                                        for rec in mat["records"]])
        checkpointed_fit(fdir / f"u{r.updates}", model, examples, stream(list(examples), mat["seeds"]["order"], r.updates),
                         recipe, seed=mat["seeds"]["training"], start_state=adapter_state(model), checkpoint_every=r.updates)
        cal, qual, passed = qualify(mat, hist)
        used = r.updates
        if not passed and r.escalation_updates:
            checkpointed_fit(fdir / f"u{r.escalation_updates}", model, examples,
                             stream(list(examples), mat["seeds"]["order"], r.escalation_updates), recipe,
                             seed=mat["seeds"]["training"], start_state=adapter_state(model),
                             checkpoint_every=r.escalation_updates, resume_from=fdir / f"u{r.updates}" / "checkpoint.pt")
            used = r.escalation_updates
            cal, qual, passed = qualify(mat, hist)
        base = {rd: sum(cal[x["history_id"]]["base"][rd][t] == _candidates(x, rd)[f"ep{t}"] for x in hist for t in range(3))
                / max(1, 3 * len(hist)) for rd in READS}
        failed = ([] if passed else ["acquisition"]) + [f"base {rd}" for rd, v in base.items() if v > a.base_max]
        (fdir / "qualification.json").write_text(dumps({"fit": mat["fit"], "updates_used": used,
                                                        "base_correct_share": base, "failed": failed,
                                                        "qualified": qual}, indent=1))
        if failed:
            detach_lora(model)
            if k == 0:
                break
            continue
        if prefix is None:
            prefix = {rd: fixed_prefix([cal[x["history_id"]]["raw"][rd][t]["text"] for x in hist for t in range(3)],
                                       [list(_candidates(x, rd).values()) for x in hist for t in range(3)],
                                       [cal[x["history_id"]]["raw"][rd][t]["done"] for x in hist for t in range(3)])
                      for rd in READS}
            (out / "answer-prefix.json").write_text(dumps(prefix, indent=1))
        if k == 0:
            prof = _layer_table({**mat, "histories": hist}, save_level(mat, hist, profile_layers, 1), qual,
                                profile_layers, 1, PROFILE_COLUMNS, B=a.B, seed=a.seed)
            win = _window(prof)
            (out / "window.json").write_text(dumps({"window": win, "profile": prof}, indent=1))
            if win is not None:
                save_level(mat, hist, win, 2)
        else:
            save_level(mat, hist, win, 1)
            save_level(mat, hist, win, 2)
        detach_lora(model)
    table.write(out / "rows.jsonl", rows, "rows", COLUMNS)
    table.write(out / "scores.jsonl", scores, "scores")


def estimate_stage(cfg, out):
    e, results, info = cfg.study, [], run_info(cfg)
    rows = table.read(out / "rows.jsonl", "rows", COLUMNS)
    if rows.empty:
        return table.write(out / "estimates.jsonl", results, "estimates")
    sc = table.read(out / "scores.jsonl", "scores")
    full, first = table.score_bank(sc, "full"), table.score_bank(sc, "first_token")
    material = e.inputs.materials or out / "materials"
    for (fit, level), group in rows.groupby(["block", "level"]):
        mat = read_json(f"{material}/fit-{fit}.json")
        qualified = read_json(out / f"fit-{fit}" / "qualification.json")["qualified"]
        per, layers = defaultdict(list), set()
        for r in group.to_dict("records"):
            layer = int(r["layer"]) if r["layer"] is not None else None
            if layer is not None:
                layers.add(layer)
            per[r["subject"]].append({"arm": r["arm"], "layer": layer, "level": level, "T": r["tenure"],
                                      "order": r["form"], "read": r["question"], "value": r["identity"],
                                      "prefixed_scores": full.get(r["row"], {}), "first_token_scores": first.get(r["row"], {})})
        report = _layer_table(mat, per, qualified, sorted(layers), level, REPORT_COLUMNS, B=e.analysis.B, seed=e.analysis.seed)
        results += [estimate_row(name, {"fit": int(fit), "level": int(level), "layer": layer}, "mean", r["estimate"],
                                 r["ci"], n_units=r["n"], unit="history", **info)
                    for layer, metrics in report.items() for name, r in metrics.items()]
    table.write(out / "estimates.jsonl", results, "estimates")


STAGES = {"plan": plan, "run": run, "estimate": estimate_stage}
