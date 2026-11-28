"""Induce a near-handover time error and calibrate the requested-time write."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import table
from src.core.outcomes import decoded, labelled
from src.core.stats import where
from src.data.history import read_support
from src.interventions import Row, capture, run as forward
from src.methods.controls import TOLERANCE, matched
from src.methods.patching import patches
from src.methods.probing import frame_features
from src.models import load_model
from src.study import plans, units as su
from src.study.arms import Arm, compose, interchange, set_state
from src.study.runner import Study, Unit, run_info, unit_rows
from src.utils.formats import iter_jsonl, read_json, sha256_file, write_json
from src.utils.hashing import seeded_key


def _native_correct(row, holders):
    return (row.get("done") is True and not row.get("technical") and not row.get("missing")
            and row.get("presentation_class") in ("correct", "hedged_single")
            and row.get("endorsed") == holders)


def _pair_rules(base, source, mid, margin, limit):
    holders = base["G"] + source["G"]
    return {
        "non_singleton_applicable_endpoint": len(base["G"]) == len(source["G"]) == 1,
        "same_holder": base["G"] != source["G"],
        "no_single_transition_year": abs(base["year"] - source["year"]) == 1 or (
            mid is not None and len(mid["G"]) != 1 and not (set(mid["G"] + mid["U"]) - set(holders))),
        "endpoint_generation_not_correct": base["correct"] and source["correct"],
        "missing_canonical_score": np.isfinite(margin),
        "margin_above_limit": margin <= limit,
    }


def select_pairs(taxonomy, limit, seed):
    """Keep all eligible one-year pairs, then the lowest hash two-year pair per subject."""
    histories, second, scheduled, excluded = defaultdict(dict), defaultdict(list), [], {}
    for r in taxonomy.values():
        histories[r["history_id"]][r["year"]] = r
    for series in histories.values():
        for year, base in series.items():
            for offset in (-2, -1, 1, 2):
                other_year = year + offset
                source = series.get(other_year)
                if source is None:
                    continue
                b, s = base["state_id"], source["state_id"]
                pair_id = f"{b}<{s}"
                scores = base["scores"]
                g, w = next(iter(base["G"]), None), next(iter(source["G"]), None)
                a, z = scores.get(g), scores.get(w)
                margin = float(a - z) if a is not None and z is not None and np.isfinite([a, z]).all() else np.nan
                rules = _pair_rules(base, source, series.get((year + other_year) // 2), margin, limit)
                if reason := next((name for name, ok in rules.items() if not ok), None):
                    excluded[pair_id] = reason
                    continue
                pair = dict(pair_id=pair_id, base=b, source=s, history_id=base["history_id"],
                            subject_id=base["subject_id"], year=year, source_year=other_year, span=abs(offset),
                            gold=g, alternate=w, margin_nats=margin)
                (scheduled if abs(offset) == 1 else second[base["subject_id"]]).append(pair)
    for group in second.values():
        chosen, *unused = sorted(group, key=lambda p: seeded_key(seed, p["subject_id"], p["base"], p["source"]))
        scheduled.append(chosen)
        excluded.update((p["pair_id"], "other_pair_selected_by_hash") for p in unused)
    return sorted(scheduled, key=lambda p: (p["span"], p["pair_id"])), excluded


def _date(q, b, s):
    a, z, date = q.ids(b), q.ids(s), list(q.pos(b).year)
    if date and date == list(q.pos(s).year) and len(a) == len(z):
        changed = {i for i, (x, y) in enumerate(zip(a, z)) if x != y}
        if changed and changed <= set(date):
            return date
    return []


def _taxonomy(fr, support):
    """Primary applicability, completed native answers and canonical full scores on the same P1 prompts."""
    q, histories = fr.questions, read_support(support)
    scope = set(fr.known.table["id"])
    labels = {r["state"]: r for r in iter_jsonl(fr.labels) if r["form"] == fr.form
              and r.get("state_kind") == "annual" and r["state"] in scope and not r.get("excluded")}
    scores, ids = defaultdict(dict), {r["row"] for r in labels.values()}
    for r in iter_jsonl(Path(fr.labels).with_name("scores.jsonl")):
        if r["kind"] == "full" and r["row"] in ids:
            scores[r["row"]][r["candidate"]] = r["value"]
    out = {}
    for sid in scope:
        row, native = q.rows[sid], labels.get(sid, {})
        app = histories[row["history_id"]].applicability(row["year"])
        G, U = app["applicable_ids"], app["uncertain_ids"]
        keys = ("state_id", "history_id", "subject_id", "year")
        out[sid] = {**{k: row[k] for k in keys}, "G": G, "U": U,
                    "correct": _native_correct(native, G), "prompt": native.get("prompt"),
                    "scores": scores.get(native.get("row"), {})}
    return out


def _band_maps(fr, path):
    maps = read_json(path)
    for fid, m in maps.items():
        if m["sha256"] != sha256_file(fr.run / "frames" / f"{fid}.pt"):
            raise ValueError(f"{fid}: the decoder was fitted in a different frame")
    return maps


def roster(cfg, out):
    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run, load_model(cfg.model, weights=False))
    q, band, maps = fr.questions, fr.sites["band"], _band_maps(fr, e.inputs.decoder)
    if not band or not 0 <= e.early_block < min(band):
        raise ValueError("The induction block must precede the write band")
    pool, taxonomy = defaultdict(list), _taxonomy(fr, e.inputs.support)
    for r in su.correct_states(fr):
        pool[r.time, fr.fold[r.subject]].append(r)
    selected, excluded = select_pairs(taxonomy, e.margin_limit, e.roster_seed)

    for p in selected:
        b, s, y = p["base"], p["source"], p["year"]
        fold, inner = fr.fold[p["subject_id"]], fr.inner[p["subject_id"]]
        fid = fr.frame_id("band", 1 - fold)
        order = sorted((r.id for r in pool[y, fold] if fr.inner[r.subject] != inner),
                       key=lambda d: seeded_key(fr.key, "W2", b, d))[:2]
        donors = [d for d in order if q.aligned(b, d)]
        date = _date(q, b, s)
        ids = [q.ids(sid) for sid in (b, s)]
        checks = {"date_layout": bool(date),
                  "scored_prompt": all(q.answer.question(q.rows[x]["text"]) == taxonomy[x]["prompt"] for x in (b, s)),
                  "heldout_frame": fr.bases("band", 1 - fold) is not None,
                  "donor": bool(donors), "decoder": str(inner) in maps.get(fid, {}).get("weights", {})}
        p.update(fold=fold, inner=inner, frame=fid, donor=next(iter(donors), None), donor_slots=order,
                 date_positions=date, date_token_ids=[[x[i] for i in date] for x in ids], checks=checks)
    plans.require([p for p in selected if all(p["checks"].values())], "runnable calendar pairs")
    frozen = dict(scheduled=selected, excluded=excluded, band=band, early_block=e.early_block, form=fr.form)
    path = out / "roster.json"
    if path.exists() and read_json(path) != frozen:
        raise ValueError(f"Roster changed. Use a new run directory instead of replacing {path}")
    if not path.exists():
        write_json(path, frozen)


ARMS = {"sham": "reference", "explicit": "reference", "induced": "treatment", "repair": "treatment",
        "repair~dose": "control"}


def _measure(model, q, p, e, B, weights, unit, info):
    b, s, donor = p["base"], p["source"], p["donor"]
    date, R, band = _date(q, b, s), q.R(b), sorted(B)
    ids = {x: q.ids(x) for x in (b, s)}
    if (date != p["date_positions"] or [[ids[x][i] for i in date] for x in (b, s)] != p["date_token_ids"]
            or not q.aligned(b, donor)):
        raise ValueError(f"Prompt or donor layout changed for {unit.id}")
    early, last = e.early_block, date[-1]
    src, years = {}, {}

    def take(sid, h):
        src[sid] = h.detach().cpu()
        return h

    forward(model, [Row(prompt=ids[x], score=False,
                        patches=patches({early: lambda h, x=x: take(x, h)}, [last])) for x in (b, s)],
            prefix=last, batch=e.batch)
    sham = set_state("sham", {early: src[b]}, [last], layer=str(early), span="time", source="self",
                     source_unit=b, source_time=p["year"])
    induced = set_state("induced", {early: src[s]}, [last], layer=str(early), span="time", source="alternate",
                        source_unit=s, source_time=p["source_year"])
    explicit = Arm("explicit", role="reference", build=lambda rec, m: ([], ()), prompt=ids[s],
                   columns={"question": "source", "time": p["source_year"], "source_unit": s})

    def observe(arm):
        def build(rec, m):
            ps, es = arm.build(rec, m)
            def mean(layer, h):
                means[layer] = h.float().mean(0).half().double().cpu().numpy()
                return h
            means = years[arm.name] = {}
            return ps + patches({l: lambda h, l=l: mean(l, h) for l in band}, R), es
        return replace(arm, build=build)

    states = capture(model, [q.ids(donor)], q.R(donor), layers=band)[:, 0].half().float().cpu()
    write = interchange("repair", B, dict(zip(band, states)), R, layer=",".join(map(str, band)), span="read",
                        source="same_time", source_unit=donor, source_time=p["year"], frame=p["frame"])
    arms = [observe(replace(sham, role="reference")), observe(explicit), observe(induced),
            compose("repair", induced, write), compose("repair~dose", induced, matched(write, "dose", e.dose_seed),
                                                      op="set_state+dose")]
    qids = list(unit.labels.values()) + sorted(q.holders(b) - set(unit.labels.values()))
    unit.prompt, unit.candidates = ids[b], dict(zip(qids, q.conts(b, qids)))
    arms[1] = replace(arms[1], candidates=dict(zip(qids, q.conts(s, qids))))
    engine = dict(native=False, max_new=e.max_new, stop_text=q.stop_text, batch=e.batch, score_chunk=None)
    read = lambda u, tokens, done: q.read(b, tokens, done)
    # Both questions have the same historical holders. Only the explicit row uses the source year for classification.
    study = Study("calibration", lambda: [unit], lambda _: arms, read, engine=engine)
    rows, scores = unit_rows(model, study, unit, info)
    explicit_read = q.read(s, rows[1]["tokens"], rows[1]["done"])
    rows[1].update(explicit_read)
    if rows[0]["write_norm"] != 0:
        raise ValueError(f"The sham changed the early state of {unit.id}")
    for i, row in enumerate(rows):
        if row["arm"] not in years:
            continue
        feats = frame_features(years[row["arm"]], B, band)
        year = float(np.append(feats, 1) @ weights)
        scores.append(dict(i=i, kind="decode", candidate="year", value=year))
    if not all(np.isfinite(s["value"]) for s in scores):
        raise FloatingPointError(f"Nonfinite score for {unit.id}")
    return rows, scores


def run(cfg, out):
    e, info = cfg.study, run_info(cfg)
    frozen = read_json(out / "roster.json")
    model = load_model(cfg.model)
    fr = su.FramesRun(e.inputs.frames_run, model)
    if (frozen["band"], frozen["early_block"], frozen["form"]) != (fr.sites["band"], e.early_block, fr.form):
        raise ValueError("The configured sites or form differ from the frozen roster")
    maps = _band_maps(fr, e.inputs.decoder)
    rows, scores = [], []
    scheduled = frozen["scheduled"]
    if e.limit is not None:
        scheduled = [p for p in scheduled if all(p["checks"].values())][:e.limit]
    for p in scheduled:
        unit = Unit(p["pair_id"], p["subject_id"], [], labels={"gold": p["gold"], "alternate": p["alternate"]},
                    columns=dict(history=p["history_id"], time=p["year"], form=fr.form, scenario="real",
                                 fold=p["fold"], split="eval", stratum=str(p["span"])))
        failed = ", ".join(k for k, ok in p["checks"].items() if not ok)
        if failed:
            recs = [{**info, **unit.columns, "unit": unit.id, "subject": unit.subject, "labels": unit.labels,
                     "question": "base", "arm": a, "role": role, "missing": failed} for a, role in ARMS.items()]
            vals = []
        else:
            B = fr.bases("band", 1 - p["fold"])
            weights = maps[p["frame"]]["weights"][str(p["inner"])]
            recs, vals = _measure(model, fr.questions, p, e, B, weights, unit, info)
        for rec in recs:
            rec["row"] = len(rows)
            rows.append(rec)
        scores.extend({**{k: v for k, v in sc.items() if k != "i"}, "row": recs[sc["i"]]["row"]} for sc in vals)
    table.write(out / "rows.jsonl", rows, "rows")
    table.write(out / "scores.jsonl", scores, "scores")


def transform(rows, scores, cfg):
    """Put cross-arm outcomes on the rows that anchor their estimands."""
    keys = ["model", "form", "unit"]
    index = pd.MultiIndex.from_frame(rows[keys])

    def at(arm, value):
        selected = rows["arm"] == arm
        vals = pd.Series(value[selected].to_numpy(), index=index[selected])
        return pd.Series(vals.reindex(index).to_numpy(), index=rows.index)

    valid = rows["missing"].isna()
    gold = valid & rows["identity"].eq(labelled(rows, "gold"))
    wrong = valid & rows["identity"].eq(labelled(rows, "alternate"))
    induction = at("sham", gold).eq(True) & at("induced", wrong).eq(True)
    mode_ok = rows["missing"].ne("mode_violation")
    match = (rows["match_error"].le(TOLERANCE) |
             (rows["write_target"].eq(0) & rows["write_norm"].eq(0)))
    paired = induction & at("repair~dose", match & mode_ok).eq(True) & at("repair", mode_ok).eq(True)
    year = decoded(rows, scores)
    sham = at("sham", year)
    shift = np.sign(at("explicit", year) - sham) * (at("induced", year) - sham)
    return rows.assign(scheduled=1, induction=induction, paired=paired, repair_gold=gold,
                       repair_only=gold & ~at("repair~dose", gold).eq(True), decoded_shift=shift), scores


@where
def successful_induction(rows):
    return rows["induction"]


@where
def matched_induction(rows):
    return rows["paired"]


STAGES = {"roster": roster, "run": run}
TRANSFORM = transform
