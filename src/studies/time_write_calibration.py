"""Induce a near-handover time error and calibrate the requested-time write."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.core.outcomes import decoded, labelled
from src.core.stats import where
from src.data.history import read_support
from src.interventions import capture
from src.interventions.hooks import dtype_of
from src.methods.controls import TOLERANCE, calibrate, matched, seeded_gaussian
from src.methods.patching import patches
from src.methods.steering import add as add_vector, project
from src.methods.probing import frame_features
from src.models import load_model
from src.studies.time_write import Context
from src.study import units as su
from src.study.arms import NATIVE, Arm, add, compose, interchange, set_state
from src.study.runner import Study, Unit, run_info, run_study
from src.utils.formats import iter_jsonl, read_json, sha256_file
from src.utils.hashing import seeded_int, seeded_key


def _native_correct(row, holders):
    return (row.get("done") is True and not row.get("technical") and not row.get("missing")
            and row.get("presentation_class") in ("correct", "hedged_single")
            and row.get("endorsed") == holders)


def select_pairs(taxonomy, limit, seed, *, margin_min=None):
    """Keep all eligible one-year pairs, then the lowest hash two-year pair per subject."""
    histories, second, scheduled = defaultdict(dict), defaultdict(list), []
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
                mid = series.get((year + other_year) // 2)
                if (len(base["G"]) != 1 or len(source["G"]) != 1 or g == w
                        or not (base["correct"] and source["correct"]) or not margin <= limit
                        or (abs(offset) == 2 and (mid is None or len(mid["G"]) == 1
                                                  or set(mid["G"] + mid["U"]) - {g, w}))
                        or (margin_min is not None and margin <= margin_min)):
                    continue
                pair = dict(pair_id=pair_id, base=b, source=s, history_id=base["history_id"],
                            subject_id=base["subject_id"], year=year, source_year=other_year, span=abs(offset),
                            gold=g, alternate=w, margin_nats=margin)
                (scheduled if abs(offset) == 1 else second[base["subject_id"]]).append(pair)
    for group in second.values():
        scheduled.append(min(group, key=lambda p: seeded_key(seed, p["subject_id"], p["base"], p["source"])))
    return sorted(scheduled, key=lambda p: (p["span"], p["pair_id"]))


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


def induction_sites(e, band):
    if not band:
        raise ValueError("calibration requires the published write band")
    depths = list(e.induction_blocks)
    if len(set(depths)) != len(depths) or any(type(l) is not int or not 0 <= l < min(band) for l in depths):
        raise ValueError("Each zero-based date induction block must precede the first write band layer")
    operator = e.induction_operator
    sites = [{"operator": "date_token", "block": l} for l in depths] if operator != "complement" else []
    if operator != "date_token":
        sites.append({"operator": "complement", "block": min(band)})
    return sites


COLUMNS = {"induction_block": int, "induction_operator": str, "margin_stratum": str, "pair": str}


def complement_vectors(h, alt, basis, seed):
    """Match the random complement dose after casting back to the model dtype."""
    raw = alt.float() - h.float()
    B = basis.to(h.device)
    delta = project(raw, B, "out")
    target = float((add_vector(h, delta).float() - h.float()).norm())
    rnd = seeded_gaussian(h.shape, seed).to(h.device)
    direction = project(rnd, B, "out")
    scale, _, result = calibrate(h, direction, target)
    if scale is None or result.get("unmatched"):
        return raw, None
    return raw, rnd * scale


def arms(model, q, u, e):
    p, site, B = (u.data[k] for k in ("pair", "site", "basis"))
    if missing := u.data["missing"]:
        return [Arm("sham", role="reference", build=lambda *_: missing),
                Arm("induced", build=lambda *_: missing)]
    b, s, donor = p["base"], p["source"], p["donor"]
    date, R, band = p["date_positions"], q.R(b), sorted(B)
    block, is_out = site["block"], site["operator"] == "complement"
    positions = R if is_out else [date[-1]]
    src = capture(model, [q.ids(b), q.ids(s)], positions, layers=[block])[0].to(dtype_of(model))
    columns = dict(layer=str(block), span="read" if is_out else "time")
    alternate = dict(source="alternate", source_unit=s, source_time=p["source_year"])
    backgrounds = []
    if is_out:
        raw, rnd = complement_vectors(src[0], src[1], B[block], seeded_int(e.dose_seed, u.id, block, digits=12))
        def injury(name, v, **cols):
            return add(name, {block: v}, positions, bases={block: B[block]}, part="out", **columns, **cols)
        sham = injury("sham", torch.zeros_like(raw), source="self")
        backgrounds.append((injury("induced", raw, **alternate), "repair"))
        if rnd is not None:
            backgrounds.append((injury("random_induced", rnd, source="random_complement"), "random_repair"))
    else:
        sham = set_state("sham", {block: src[0]}, positions, **columns, source="self")
        backgrounds.append((set_state("induced", {block: src[1]}, positions, **columns, **alternate), "repair"))

    def observe(arm):
        def build(rec, m):
            ps, es = arm.build(rec, m)
            def mean(layer, h):
                means[layer] = h.float().mean(0).half().double().cpu().numpy()
                return h
            means = u.data["decodes"][arm.name] = {}
            return ps + patches({l: lambda h, l=l: mean(l, h) for l in band}, R), es
        return replace(arm, build=build)

    qids = list(u.candidates)
    explicit = replace(NATIVE, name="explicit", role="reference", prompt=q.ids(s),
                       candidates=dict(zip(qids, q.conts(s, qids), strict=True)),
                       columns={"question": "source", "time": p["source_year"], "source_unit": s})
    out = [NATIVE, observe(replace(sham, role="reference")), observe(explicit)]
    states = capture(model, [q.ids(donor)], q.R(donor), layers=band)[:, 0].half().float().cpu()
    for induced, name in backgrounds:
        write = interchange(name, B, dict(zip(band, states, strict=True)), R, layer=",".join(map(str, band)),
                            span="read", source="same_time", source_unit=donor, source_time=p["year"],
                            frame=p["frame"])
        out += [observe(induced), compose(name, induced, write),
                 compose(name + "~dose", induced, matched(write, "dose", e.dose_seed))]
    return out


def readout(ctx, u, arm, res):
    p = u.data["pair"]
    row = ctx.read(p["source" if arm.name == "explicit" else "base"], res.tokens, res.done)
    if means := u.data["decodes"].get(arm.name):
        basis = u.data["basis"]
        feats = frame_features(means, basis, sorted(basis))
        return row, [dict(kind="decode", candidate="year", value=float(np.append(feats, 1) @ u.data["weights"]))]
    return row, []


def units(ctx, e, maps, sites):
    fr, q = ctx.frames, ctx.q
    frozen = e.inputs.get("roster")
    if frozen:
        roster = read_json(frozen)
        if (roster["band_zero_based"], roster["form"]) != (fr.sites["band"], fr.form):
            raise ValueError("The frozen roster uses a different band or question form")
        selected = [(p, p["margin_stratum"]) for p in roster["scheduled"]]
        if len({p["pair_id"] for p, _ in selected}) != len(selected):
            raise ValueError("Duplicate pair in the frozen roster")
    else:
        taxonomy = _taxonomy(fr, e.inputs.support)
        selected = [(p, "primary") for p in select_pairs(taxonomy, e.margin_limit, e.roster_seed)]
        if e.margin_screen is not None:
            selected += [(p, "extended") for p in select_pairs(taxonomy, e.margin_screen, e.roster_seed,
                                                              margin_min=e.margin_limit)]
    pairs = []
    for p, stratum in selected:
        b, s = p["base"], p["source"]
        w = ctx.row[b]
        fid, basis, _ = ctx.frame("band", w["fold"])
        weights = maps.get(fid, {}).get("weights", {}).get(str(w["inner"]))
        date = _date(q, b, s)
        if frozen:
            compatible = (date == p["date_positions"] and date
                          and [w["fold"], w["inner"]] == [p["fold"], p["inner"]]
                          and p["gold"] in q.holders(b) and p["alternate"] in q.holders(s))
            if not compatible or basis is None or weights is None:
                raise ValueError(f'{p["pair_id"]}: frozen layout, folds, holders or decoder differ')
        else:
            compatible = (date and basis is not None and weights is not None
                          and all(q.answer.question(q.rows[x]["text"]) == taxonomy[x]["prompt"] for x in (b, s)))
        locked = p.get("donor") if frozen else None
        if locked:
            d = ctx.row[locked]
            if (d["year"] != w["year"] or d["fold"] != w["fold"] or d["inner"] == w["inner"]
                    or d["subject_id"] == w["subject_id"] or not q.aligned(b, locked)):
                raise ValueError(f'{p["pair_id"]}: frozen donor no longer matches the prompt or fold')
        order = ctx.donor_order(w, p["year"]) if compatible and not locked else []
        pairs.append((p | {"frame": fid, "date_positions": date}, stratum, w, basis, weights, order))
    if e.limit is not None:
        pairs = [p for p in pairs if p[-1] or p[0].get("donor")][:e.limit]
    donors = dict(ctx.qualified_donors((row[-1] for row in pairs), 1))
    for i, (p, stratum, w, basis, weights, _) in enumerate(pairs):
        p["donor"] = p.get("donor") or donors.get(i)
        missing = None if p["donor"] else "no compatible donor, date layout or frame"
        b = p["base"]
        labels = {"gold": p["gold"], "alternate": p["alternate"]}
        qids = list(labels.values()) + sorted(q.holders(b) - set(labels.values()))
        candidates = dict(zip(qids, q.conts(b, qids), strict=True))
        for site in sites:
            op, block = site["operator"], site["block"]
            uid = p["pair_id"] if len(sites) == 1 else f'{p["pair_id"]}|{op}@{block}'
            yield Unit(uid, p["subject_id"], q.ids(b), candidates, labels,
                       dict(history=p["history_id"], time=p["year"], form=fr.form, scenario="real",
                            fold=w["fold"], split="eval", stratum=str(p["span"]), pair=p["pair_id"],
                            margin_stratum=stratum, induction_operator=op, induction_block=block),
                       dict(pair=p, site=site, basis=basis, weights=weights, decodes={}, missing=missing))


def run(cfg, out):
    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run, load_model(cfg.model))
    ctx = Context(cfg, frames=fr)
    sites = induction_sites(e, fr.sites["band"])
    maps = _band_maps(fr, e.inputs.decoder)
    engine = dict(native=False, max_new=e.max_new, stop_text=fr.questions.stop_text, batch=e.batch, score_chunk=None, prefix=0)
    study = Study(e.name, lambda: units(ctx, e, maps, sites), lambda u: arms(fr.model, fr.questions, u, e),
                  ctx.read, COLUMNS, engine, read_arm=lambda u, a, r: readout(ctx, u, a, r))
    run_study(fr.model, study, out, run_info(cfg))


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
    mode_ok = valid | rows["missing"].eq("technical")
    match = (rows["match_error"].le(TOLERANCE) |
             (rows["write_target"].eq(0) & rows["write_norm"].eq(0)))
    sham_correct = at("sham", gold).eq(True)

    def paired_induction(induced, repair):
        induction = sham_correct & at(induced, wrong).eq(True)
        dose = repair + "~dose"
        paired = induction & at(dose, match & mode_ok).eq(True) & at(repair, mode_ok).eq(True)
        return induction, paired, gold & ~at(dose, gold).eq(True)

    induction, paired, repair_only = paired_induction("induced", "repair")
    random_induction, random_paired, random_repair_only = paired_induction("random_induced", "random_repair")
    year = decoded(rows, scores)
    sham = at("sham", year)
    if rows["induction_operator"].notna().any():
        sign = np.sign(at("explicit", rows["time"]) - at("sham", rows["time"]))
    else:
        sign = np.sign(at("explicit", year) - sham)
    shift = sign * (at("induced", year) - sham)
    complete = at("induced", rows["tokens"].notna()).eq(True)
    random_shift = sign * (at("random_induced", year) - sham)
    explicit_shift = sign * (at("explicit", year) - sham)
    return rows.assign(scheduled=1, induction=induction, paired=paired, repair_gold=gold,
                       repair_only=repair_only, decoded_shift=shift,
                       completed=complete, induction_yield=induction.where(complete),
                       matched_count=paired, random_induction=random_induction, random_paired=random_paired,
                       random_repair_only=random_repair_only,
                       random_decoded_shift=random_shift, explicit_decoded_shift=explicit_shift), scores


@where
def primary_margin(rows):
    return rows["margin_stratum"].isna() | rows["margin_stratum"].eq("primary")


@where
def successful_induction(rows):
    return rows["induction"]


@where
def matched_induction(rows):
    return rows["paired"]


@where
def random_matched_induction(rows):
    return rows["random_paired"]


STAGES = {"run": run}
TRANSFORM = transform
