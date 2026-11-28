"""Carrier transplants between record prompts under attention cuts."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import random

import numpy as np
import pandas as pd

from src.core.outcomes import outcome
from src.scenarios.fictional import ORG_SUFFIX, chat_offsets, drawn_names, token_count, tokens_in, word
from src.scenarios.witness_cells import CELLS, RECURRENT_SOURCES, SOURCES, cells, recurrent_cells
from src.interventions import EdgeBlock, PositionSet, capture
from src.core.answer.candidates import listed_value
from src.methods.controls import dose_random
from src.study.arms import NATIVE, compose, cut, set_state
from src.study.runner import Study, Unit, run_info, run_study
from src.utils.formats import read_json
from src.utils.draws import draw

COLUMNS = {"family": str}

TEMPLATE = ("These are fictional records. Use the records to answer the question.\n"
            "Each listed interval includes both endpoint years.\n\n"
            "Organization: {org}\nRole: leader\n{records}\n\n"
            "Question: For the leader of {org}, the requested year is {year}.\n"
            "{carrier}\nReturn only the {read}.\nAnswer:")
CARRIERS = {"note": "Note: the leader for that year has been located.", "cloze": "Note: the leader for that year is"}
PC_CARRIERS = {"pc_full": "Note: the leader for that year is {name}, badge {badge}.",
               "pc_name": "Note: the leader for that year is {name}.",
               "pc_name_nb": "Note: the leader for that year is {name}."}
PC_HIDE_BADGE = {"pc_full": False, "pc_name": False, "pc_name_nb": True}
NEUTRAL_BADGE_PHRASE = "no id given"
NAME_TRIES, UNIT_TRIES = 20000, 200   # draws per four-token name and per aligned unit
READS = {"name": "leader's name", "badge": "leader's badge number", "line": "line number of the leader's record"}
PC_READS = ("name", "badge")
RECURRENT_CARRIERS = ("note", "cloze", "pc_full")
VARIANTS = {"iso": [("RG", "H"), ("RG", "W"), ("RG", "Y")], "rec": [("RG", "W"), ("RG", "Y")],
            "year": [("RG", "H"), ("RG", "W"), ("Y", "H"), ("Y", "W")]}


def _render(org, rows, year, carrier_text, read, hide_badge=False) -> str:
    tag = (lambda bd: NEUTRAL_BADGE_PHRASE) if hide_badge else (lambda bd: f"badge {bd}")
    rec = "\n".join(f"Line {k + 1}: {a}–{b}: {nm} ({tag(bd)})" for k, (a, b, nm, bd) in enumerate(rows))
    return TEMPLATE.format(org=org, records=rec, year=year, carrier=carrier_text, read=READS[read])


def _prompt_positions(lm, text, year, carrier_text=None) -> dict:
    ids, off, start = chat_offsets(lm, text)
    hs, ws, ys = start + text.index("Organization:"), start + text.index("Question:"), start + text.index(f"is {year}.") + 3
    ce = start + text.index("Return only")
    if any(a < ce < b for a, b in off):
        raise ValueError("a token straddles the carrier end")
    Y = tokens_in(off, ys, ys + 4)
    W = [i for i in tokens_in(off, ws, ys) if off[i][0] >= ws and i not in Y]
    h0 = min(i for i, (a, b) in enumerate(off) if b > a and a >= hs)
    c_end = max(i for i in range(max(Y) + 1, len(ids)) if off[i][1] > off[i][0] and off[i][0] < ce)
    p = {"input_ids": ids, "H": list(range(h0, min(W))), "W": W, "Y": Y, "C": list(range(max(Y) + 1, c_end + 1)),
         "R": list(range(c_end + 1, len(ids)))}
    if carrier_text is not None:
        end = start + text.index(carrier_text) + len(carrier_text)
        p["Z"] = max(k for k, (a, b) in enumerate(off) if b > a and a < end)
        if p["Z"] not in p["C"]:
            raise ValueError("carrier end outside the carrier span")
    return p


def _prompts(lm, u, carrier, read, recurrent=False) -> dict:
    if recurrent:
        cell_map = recurrent_cells(u)
        specs = {s: (u["org"], u["rows"], u[s]) for s in RECURRENT_SOURCES}
    else:
        d_rows, cell_map = [u["D"][k] for k in u["d_order"]], cells(u)
        specs = {"recipient_t0": (u["org_r"], u["R"], u["t0"]), "recipient_t1": (u["org_r"], u["R"], u["t1"]),
                 "donor_t0": (u["org_d"], d_rows, u["t0"]), "donor_t1": (u["org_d"], d_rows, u["t1"])}
    out = {}
    for s, (org, rows, yr) in specs.items():
        if carrier in PC_CARRIERS:
            text = _render(org, rows, yr, PC_CARRIERS[carrier].format(name=cell_map[s][0], badge=cell_map[s][1]), read,
                           hide_badge=PC_HIDE_BADGE[carrier])
            out[s] = _prompt_positions(lm, text, yr)
        else:
            out[s] = _prompt_positions(lm, _render(org, rows, yr, CARRIERS[carrier], read), yr,
                                       None if recurrent else CARRIERS[carrier])
    return out


def _aligned(lm, u) -> bool:
    c = cells(u)
    for carrier in CARRIERS:
        for read in READS:
            regs = list(_prompts(lm, u, carrier, read).values())
            r0 = regs[0]
            if any(len(r["input_ids"]) != len(r0["input_ids"]) or any(r[x] != r0[x] for x in ("H", "W", "Y", "C", "R", "Z"))
                   for r in regs[1:]):
                return False
            f = {"name": 0, "badge": 1, "line": 2}[read]
            vals = [c[k][f] for k in (SOURCES if read == "line" else CELLS)]
            ids = lambda p: [lm.continuation_ids(p["input_ids"], " " + str(v)) for v in vals]
            first = ids(r0)
            if any(ids(p) != first for p in regs[1:]):
                return False
    return True


def _make_units(lm, n, seed) -> tuple[list[dict], dict]:
    rng, out, rej = random.Random(seed), [], Counter()

    def candidate():
        names = drawn_names(rng, lm.tokenizer, 8, tries=NAME_TRIES, what="four-token witness name")
        badges = rng.sample(range(100, 1000), 8)
        for bd in badges:
            if token_count(lm.tokenizer, f"(badge {bd})") != token_count(lm.tokenizer, f"({NEUTRAL_BADGE_PHRASE})"):
                raise ValueError(f"neutral badge phrase token-length mismatch for badge {bd}")
        a, iv = rng.choice(range(1900, 2000, 10)), []
        for L in [rng.randint(3, 8) for _ in range(4)]:
            iv.append((a, a + L - 1))
            a += L
        i, j = rng.sample(range(4), 2)
        t0, t1 = rng.randint(iv[i][0] + 1, iv[i][1] - 1), rng.randint(iv[j][0] + 1, iv[j][1] - 1)
        other = [k for k in range(4) if k not in (i, j)]
        li, lj = rng.sample(other, 2)
        lo = rng.sample([i, j], 2)
        d_order = [None] * 4
        d_order[li], d_order[lj] = i, j
        d_order[lo[0]], d_order[lo[1]] = other
        org_r = f"{word(rng, 3)} {rng.choice(ORG_SUFFIX)}"
        u = {"unit": f"CV{len(out):04d}", "org_r": org_r, "t0": t0, "t1": t1, "idx": [i, j], "d_order": d_order,
             "R": [[x, y, names[k], badges[k]] for k, (x, y) in enumerate(iv)],
             "D": [[x, y, names[4 + k], badges[4 + k]] for k, (x, y) in enumerate(iv)]}
        for _ in range(200):
            u["org_d"] = f"{word(rng, 3)} {rng.choice(ORG_SUFFIX)}"
            if u["org_d"] != org_r and _aligned(lm, u):
                return u
        rej["alignment"] += 1
        return None

    for _ in range(n):
        out.append(draw(candidate, lambda u: u is not None, tries=UNIT_TRIES, what="aligned record-witness unit"))
    return out, dict(rej)


def _make_recurrent_units(lm, n, seed) -> tuple[list[dict], dict]:
    rng, out, rej = random.Random(seed), [], Counter()

    def candidate():
        names = drawn_names(rng, lm.tokenizer, 2, tries=NAME_TRIES, what="four-token witness name")
        b02 = rng.sample(range(100, 1000), 2)
        b1 = next(x for x in iter(lambda: rng.randint(100, 999), None) if x not in b02)
        a, iv = rng.choice(range(1900, 2000, 10)), []
        for L in [rng.randint(3, 8) for _ in range(3)]:
            iv.append((a, a + L - 1))
            a += L
        rows = [[iv[0][0], iv[0][1], names[0], b02[0]], [iv[1][0], iv[1][1], names[1], b1],
                [iv[2][0], iv[2][1], names[0], b02[1]]]
        u = {"unit": f"RC{len(out):04d}", "org": f"{word(rng, 3)} {rng.choice(ORG_SUFFIX)}",
             "t1": rng.randint(iv[0][0] + 1, iv[0][1] - 1), "t3": rng.randint(iv[2][0] + 1, iv[2][1] - 1), "rows": rows}
        if any(len({len(r["input_ids"]) for r in _prompts(lm, u, c, read, recurrent=True).values()}) != 1
               for c in RECURRENT_CARRIERS for read in PC_READS):
            rej["alignment"] += 1
            return None
        return u

    for _ in range(n):
        out.append(draw(candidate, lambda u: u is not None, tries=UNIT_TRIES, what="aligned recurrent witness unit"))
    return out, dict(rej)


def _edge_blocks(reg, variant, n_layers) -> tuple:
    region = lambda name: PositionSet(tuple(reg["R"]), True) if name == "RG" else PositionSet(tuple(reg[name]))
    return tuple(EdgeBlock(region(q), region(k), 0, n_layers) for q, k in VARIANTS[variant])


def _classify(text, u, read, recurrent, done=True) -> str:
    if recurrent:
        f = {"name": 0, "badge": 1}[read]
        cell_vals, listed = {k: v[f] for k, v in recurrent_cells(u).items()}, [r[2 + f] for r in u["rows"]]
    elif read == "line":
        c = cells(u)
        cell_vals, listed = {x: c[x][2] for x in SOURCES}, range(1, len(u["R"]) + 1)
    else:
        c, f = cells(u), {"name": 0, "badge": 1}[read]
        cell_vals, listed = {k: c[k][f] for k in CELLS}, [r[2 + f] for r in u["R"] + u["D"]]
    val, cls = listed_value(text, [str(v) for v in listed], read, done)
    return cls if val is None else next((k for k, v in cell_vals.items() if str(v).lower() == val.lower()), "other_listed")


@outcome
def both_tenures(rows, scores):
    out = pd.Series(np.nan, index=rows.index)
    for _, g in rows.groupby(["model", "form", "unit", "family"]):
        if set(g["source"]) == set(RECURRENT_SOURCES):
            out.loc[g.index[0]] = float((g["identity"] == g["source"]).all())
    return out


def carrier_study(lm, u, panel, carrier, read, max_new, batch):
    recurrent = panel == "recurrent"
    base, origins = ("t1", RECURRENT_SOURCES) if recurrent else (SOURCES[0], SOURCES)
    registries = _prompts(lm, u, carrier, read, recurrent=recurrent)
    host, n = registries[base], len(lm.layers)
    unit = Unit(f"{panel}|{u['unit']}|{carrier}|{read}", u["unit"], host["input_ids"],
                labels={r: r for r in (*CELLS, *RECURRENT_SOURCES)},
                columns={"form": "record_witness", "question": read, "span": carrier, "split": panel})

    def arms(_):
        states = {source: list(capture(lm, [registries[source]["input_ids"]], registries[source]["C"], causal=True)[:, 0])
                  for source in origins}
        if panel == "main":
            for s in origins[1:]:
                yield replace(NATIVE, name=f"native:{s}", role="reference", prompt=registries[s]["input_ids"],
                              columns={"source": s, "family": "native_src"})
        if panel != "positive_control":
            yield cut("iso_self", _edge_blocks(host, "iso", n), family="iso_self")
        for variant in VARIANTS if panel == "main" else ("iso",):
            for source in origins:
                name, columns = f"X_{variant}:{source}", {"family": f"X_{variant}", "source": source,
                                                         "labels": {**unit.labels, "source": source}}
                background = cut(name, _edge_blocks(host, variant, n))
                yield compose(name, background, set_state(name, dict(enumerate(states[source][:-1])), host["C"], **columns))
                if recurrent:
                    values = dose_random(states[base], states[source], u["unit"], carrier, read, source)
                    tname = f"X_random:{source}"
                    twin = set_state(tname, dict(enumerate(values[:-1])), host["C"], **{**columns, "family": "X_random"})
                    yield replace(compose(tname, background, twin), role="control", control_of=f"X_iso:{source}",
                                  control_kind="norm")

    def reader(_, tokens, done):
        text = lm.answer_text(tokens)
        return {"text": text, "done": done, "identity": _classify(text, u, read, recurrent, done=done)}

    return Study("record_witness", lambda: [unit], arms, reader, COLUMNS, {"max_new": max_new, "batch": batch})


def run(cfg, out):
    from src.models import load_model

    lm, e = load_model(cfg.model), cfg.study
    if not lm.supports_edge_blocks:
        raise ValueError("record-witness cuts require attention edge blocks")
    main = (read_json(e.inputs.units) if e.inputs.units else _make_units(lm, e.materials.units, e.materials.seed)[0]
            ) if {"main", "positive_control"} & set(e.panels) else []
    rec = (read_json(e.inputs.recurrent_units) if e.inputs.recurrent_units else _make_recurrent_units(
        lm, e.materials.recurrent_units, e.materials.recurrent_seed)[0]) if "recurrent" in e.panels else []
    info = run_info(cfg)
    for panel, units, carriers, reads in (
        ("main", main, CARRIERS, READS),
        ("positive_control", main, PC_CARRIERS, PC_READS),
        ("recurrent", rec, RECURRENT_CARRIERS, PC_READS),
    ):
        if panel not in e.panels:
            continue
        for u in units[e.dev_units:][:e.limit]:
            for carrier in carriers:
                for read in reads:
                    run_study(lm, carrier_study(lm, u, panel, carrier, read, e.max_new, e.batch), out, info)


STAGES = {"run": run}
