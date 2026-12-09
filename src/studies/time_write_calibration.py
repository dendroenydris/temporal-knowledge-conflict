"""Induce a near-handover time error and calibrate the requested-time write."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.core import table
from src.core.outcomes import decoded, labelled
from src.core.stats import where
from src.data.history import read_support
from src.data.prompts import YEARS_BEFORE_FORM, form_spec
from src.interventions import Row, capture, run as forward
from src.interventions.hooks import dtype_of
from src.methods.controls import TOLERANCE, calibrate, matched, seeded_gaussian
from src.methods.patching import patches
from src.methods.steering import add as add_vector, project
from src.methods.probing import frame_features
from src.models import load_model
from src.scenarios.fictional import same_outside
from src.studies.time_write import Context
from src.studies.time_frame_forms import Questions, offsets
from src.study import units as su
from src.study.arms import NATIVE, Arm, add, compose, interchange, set_state
from src.study.runner import Study, Unit, run_info, run_study
from src.utils.formats import append_jsonl, iter_jsonl, read_json, read_jsonl, sha256_file, write_json, write_jsonl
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
    if date and date == list(q.pos(s).year) and a != z and same_outside(a, z, date):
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


def date_states(model, q, p, block):
    position = [p["date_positions"][-1]]
    return capture(model, [q.ids(p[k]) for k in ("base", "source")], position, layers=[block])[0].to(dtype_of(model))


def date_state(src, dose):
    return src[1] if dose == 1 else torch.lerp(src[0].float(), src[1].float(), dose).to(src.dtype)


def arms(model, q, u, e):
    p, site, B = (u.data[k] for k in ("pair", "site", "basis"))
    if missing := u.data["missing"]:
        return [Arm("sham", role="reference", build=lambda *_: missing),
                Arm("induced", build=lambda *_: missing)]
    b, s, donor = p["base"], p["source"], p["donor"]
    date, R, band = p["date_positions"], q.R(b), sorted(B)
    origin = e.get("origin")
    def write(name):
        states = capture(model, [q.ids(donor)], q.R(donor), layers=band)[:, 0].half().float().cpu()
        return interchange(name, B, dict(zip(band, states, strict=True)), R,
                         layer=",".join(map(str, band)), span="read", source="same_time", source_unit=donor,
                         source_time=p["year"], frame=p["frame"])
    def observe(arm):
        def build(rec, m):
            ps, es = arm.build(rec, m)
            def mean(layer, h):
                means[layer] = h.float().mean(0).half().double().cpu().numpy()
                return h
            means = u.data["decodes"][arm.name] = {}
            return ps + patches({l: lambda h, l=l: mean(l, h) for l in band}, R), es
        return replace(arm, build=build)

    if origin and u.columns["margin_stratum"] == "origin_N":
        repair = write("same_time@band")
        return [observe(NATIVE), repair, matched(repair, "dose", e.dose_seed)]

    block, is_out = site["block"], site["operator"] == "complement"
    positions = R if is_out else [date[-1]]
    if is_out:
        src = capture(model, [q.ids(b), q.ids(s)], positions, layers=[block])[0].to(dtype_of(model))
    else:
        src = u.data["date_states"] if "date_states" in u.data else date_states(model, q, p, block)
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
        dose = u.columns.get("strength", 1.)
        backgrounds.append((set_state("induced", {block: date_state(src, dose)}, positions, **columns, **alternate), "repair"))

    sham = replace(sham, role="reference")
    out = [sham]
    if not origin:
        qids = list(u.candidates)
        explicit = replace(NATIVE, name="explicit", role="reference", prompt=q.ids(s),
                           candidates=dict(zip(qids, q.conts(s, qids), strict=True)),
                           columns={"question": "source", "time": p["source_year"], "source_unit": s})
        out = [NATIVE, observe(sham), observe(explicit)]
    repair = write("repair")
    for induced, name in backgrounds:
        w = replace(repair, name=name)
        out += [observe(induced), compose(name, induced, w),
                compose(name + "~dose", induced, matched(w, "dose", e.dose_seed))]
    return out


def readout(ctx, u, arm, res):
    p = u.data["pair"]
    row = ctx.read(p["source" if arm.name == "explicit" else "base"], res.tokens, res.done)
    if means := u.data["decodes"].get(arm.name):
        basis = u.data["basis"]
        feats = frame_features(means, basis, sorted(basis))
        year = float(np.append(feats, 1) @ u.data["weights"])
        if u.columns["margin_stratum"].startswith("origin_"):
            return row, [dict(kind="decode", candidate="literal_fraction", value=(year - p["year"]) / (p["source_year"] - p["year"]))]
        return row, [dict(kind="decode", candidate="year", value=year)]
    return row, []


def origin_pairs(ctx, e):
    """Fixed offset wording, correct numeric twins and no direct gold/alternate handover."""
    q, histories = ctx.q, ctx.final_read.support
    bank = defaultdict(dict)
    for r in su.correct_states(ctx.frames):
        if r.id in ctx.final_correct and ctx.archive[r.id]["valid_ids"] == [r.holder]:
            bank[r.history][r.time] = r.id, r.holder
    for h, years in bank.items():
        support = histories[h]
        neighbors = {frozenset((a, b)) for _, a, b in support.handovers}
        for f, literal, k, y in offsets(years):
            digit, gold = years[y]
            other, wrong = years[literal]
            if (wrong in ctx.archive[digit]["uncertain_ids"] or {gold, wrong} in neighbors
                    or not any(len(s.applicable) == 1 and s.applicable[0] not in {gold, wrong}
                               for t, s in support.years.items() if min(y, literal) < t < max(y, literal))):
                continue
            b = q.add(digit, form_spec(f, literal, k), literal_only=True)
            s = q.add(other, form_spec(f, 2 * literal - y, k), literal_only=True)
            f2 = q.add(digit, form_spec("F2", literal, k)) if e.origin.min_subjects and f == YEARS_BEFORE_FORM else None
            yield dict(pair_id=b, base=b, source=s, digit=digit, year=y, source_year=literal, span=k,
                       wording=f, f2=f2, gold=gold, alternate=wrong, history_id=h, subject_id=support.subject_id)


def units(ctx, e, maps, sites):
    fr, q = ctx.frames, ctx.q
    frozen = e.inputs.get("roster")
    origin = e.get("origin")
    if origin:
        selected = [(p, "origin_I") for p in origin_pairs(ctx, e)]
    elif frozen:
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
        w = ctx.row[p.get("digit", b)]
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
            compatible = (date and basis is not None and weights is not None and
                          (q.aligned(b, p["digit"]) and q.ids(b)[date[-1]] != q.ids(s)[date[-1]] if origin else
                           all(q.answer.question(q.rows[x]["text"]) == taxonomy[x]["prompt"] for x in (b, s))))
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
    sampling = e.get("margin_sampling") is not None
    donors = {} if sampling or origin else dict(ctx.qualified_donors((row[-1] for row in pairs), 1))
    for i, (p, stratum, w, basis, weights, order) in enumerate(pairs):
        p["donor"] = p.get("donor") or donors.get(i)
        missing = None if p["donor"] else "no compatible donor, date layout or frame"
        b = p["base"]
        labels = {"gold": p["gold"], "alternate": p["alternate"]}
        qids = list(labels.values()) + ([] if origin else sorted(q.holders(b) - set(labels.values())))
        candidates = dict(zip(qids, q.conts(b, qids), strict=True))
        for site in sites:
            op, block = site["operator"], site["block"]
            uid = p["pair_id"] if len(sites) == 1 else f'{p["pair_id"]}|{op}@{block}'
            yield Unit(uid, p["subject_id"], q.ids(b), candidates, labels,
                       dict(history=p["history_id"], time=p["year"], form=p.get("wording", fr.form), scenario="real",
                            fold=w["fold"], split="eval", stratum=str(p["span"]), pair=p["pair_id"],
                            margin_stratum=stratum, induction_operator=op, induction_block=block),
                       dict(pair=p, site=site, basis=basis, weights=weights, decodes={}, missing=missing,
                            donor_order=order))


def screen_doses(ctx, u, doses):
    p, block = u.data["pair"], u.data["site"]["block"]
    model = ctx.model
    src = date_states(model, ctx.q, p, block)
    u.data["date_states"] = src
    position = [p["date_positions"][-1]]
    names = list(u.candidates)
    g, w = (names.index(u.labels[k]) for k in ("gold", "alternate"))
    rows = {a: Row(prompt=u.prompt, continuations=list(u.candidates.values()),
                   patches=set_state("screen", {block: date_state(src, a)}, position).build([], None)[0]) for a in doses}
    scored = forward(model, list(rows.values()), batch=1, score_chunk=None)
    return {a: r.scores[g] - r.scores[w] for a, r in zip(doses, scored, strict=True)}, rows


def screen_answer(ctx, unit, row):
    r, = forward(ctx.model, [replace(row, score=False)], batch=1, max_new=ctx.max_new,
                 stop_ids=ctx.model.stop_token_ids, stop_text=ctx.stop_text)
    return ctx.read(unit.data["pair"]["base"], r.tokens, r.done) | {"tokens": list(r.tokens)}


ORIGIN_CATEGORIES = {"gold": "correct", "literal": "wrong_period"}


def origin_match(answer, role, identity):
    return su.replay_matches(answer, ORIGIN_CATEGORIES[role], [identity])


def margin_units(ctx, e, planned, out, roster=None):
    """Spend repairs on screened flips from subjects still missing in each post-induction bin."""
    from src.reanalysis.misresolution_share import margin_bins
    from src.reanalysis.write_back import write_trials

    opts, roster = e.margin_sampling, read_json(e.inputs.roster) if roster is None else roster
    cuts, doses = list(opts.cuts), list(opts.doses)
    margin_bins([], cuts)
    if not doses or not 0 < min(doses) <= max(doses) <= 1 or len(set(doses)) != len(doses):
        raise ValueError("margin sampling needs distinct induction doses in (0, 1]")
    centers = roster["native_bin_centers"]
    tested = set(roster.get("tested_full_dose", []))
    covered = {b: set(ids) for b, ids in enumerate(roster["covered_subjects"])}
    if (cuts != roster["cuts"] or len(centers) != len(cuts) + 1 or len(covered) != len(centers)
            or opts.subjects_per_bin < 1):
        raise ValueError("margin roster and sampling bins disagree")
    rp, sp, log = (out / n for n in ("rows.jsonl", "scores.jsonl", "margin_screen.jsonl"))
    done = table.read(rp, "rows", COLUMNS)
    seen = set(done.unit)
    finished = {r["unit"] for r in read_jsonl(log, missing_ok=True)}

    def credit(trials):
        for r in trials:
            if np.isfinite(r["pre"]):
                covered[int(margin_bins(r["pre"], cuts))].add(r["subject"])

    origin = e.get("origin")
    repaired = done[done.margin_stratum.eq("origin_I")]
    repairs = repaired.unit.nunique() if origin else 0
    if origin:
        finished.update(repaired.pair.dropna())
    credit(write_trials(done, induced=True, scores=table.read(sp, "scores"), origin=origin))
    active = {b for b, center in enumerate(centers) if center is not None}
    for u in planned:
        if origin and (len(finished) >= origin.attempts or repairs >= origin.induced_limit):
            break
        needed = {b for b in active if len(covered[b]) < opts.subjects_per_bin}
        if not needed:
            break
        if origin and sum(u.subject in v for v in covered.values()) >= 3:
            continue
        needed -= {b for b in needed if u.subject in covered[b]}
        choices = [a for a in doses if (a != 1 or u.id not in tested) and f"{u.id}|dose={a:g}" not in seen]
        p, order = u.data["pair"], u.data["donor_order"]
        if not needed or not choices or u.id in finished or not (p["donor"] or order):
            continue
        margins, rows = screen_doses(ctx, u, choices)
        accepted, flips = {}, []
        audit = []
        sham, attempted = None, False

        def matches(row, role, dose=None):
            ans = screen_answer(ctx, u, row)
            identity = u.labels["gold" if role == "gold" else "alternate"]
            if not origin:
                return not ans.get("missing") and ans.get("identity") == identity
            eligible = origin_match(ans, role, identity)
            audit.append(dict(dose=dose, expected_category=ORIGIN_CATEGORIES[role], expected_id=identity,
                              eligible=eligible, **ans))
            return eligible

        for b in sorted(needed, key=lambda b: (len(covered[b]), b)):
            if origin and attempted:
                break
            ranked = sorted((a for a in choices if np.isfinite(margins[a]) and margin_bins(margins[a], cuts) == b),
                            key=lambda a: (abs(margins[a] - centers[b]), a))
            for a in ranked:
                if not matches(rows[a], "literal", a):
                    continue
                flips.append(a)
                if sham is None:
                    block = u.data["site"]["block"]
                    src = u.data["date_states"][0]
                    ps, _ = set_state("sham", {block: src}, [p["date_positions"][-1]]).build([], None)
                    sham = matches(Row(prompt=u.prompt, patches=ps), "gold")
                if not sham:
                    break
                if not p["donor"]:
                    p["donor"] = next((d for _, d in ctx.qualified_donors([order], 1)), None)
                if not p["donor"]:
                    break
                unit = f"{u.id}|dose={a:g}"
                yield replace(u, id=unit, columns=u.columns | {"strength": a}, data=u.data | {"missing": None})
                repairs, attempted = repairs + 1, True
                fresh = table.read(rp, "rows")
                trial = list(write_trials(fresh[fresh.unit.eq(unit)], induced=True, scores=table.read(sp, "scores"), origin=origin))
                if trial:
                    if not np.isfinite(trial[0]["pre"]) or margin_bins(trial[0]["pre"], cuts) != b:
                        raise ValueError(f"{unit}: full-pass margin differs from the screen bin")
                    credit(trial)
                    accepted[b] = a
                if trial or origin:
                    break
        record = dict(unit=u.id, subject=u.subject, margins=margins, flips=flips, sham=sham, accepted=accepted)
        if origin:
            record.update(answers=audit, donor=p["donor"], repair_attempted=attempted)
        append_jsonl(log, record)
        if origin:
            finished.add(u.id)


def origin_units(ctx, e, planned, out):
    from src.reanalysis.misresolution_share import margin_bins
    from src.reanalysis.write_back import write_trials

    planned = sorted((u for u in planned if u.data["donor_order"]), key=lambda u: seeded_key(e.roster_seed, u.id))
    P = lambda u: u.data["pair"]
    answers = ctx.replay_of(s for u in planned for s in (P(u)["base"], P(u)["source"], P(u)["f2"]) if s)
    decisions, natural, induced, f2_subjects = [], [], [], set()
    for u in planned:
        p = P(u)
        g, w = u.labels["gold"], u.labels["alternate"]

        def decision(sid, **targets):
            ans = answers[sid]
            tests = {role: dict(expected_category=ORIGIN_CATEGORIES[role], expected_id=identity,
                                eligible=origin_match(ans, role, identity)) for role, identity in targets.items()}
            return dict(id=sid, prompt=ctx.q.rows[sid]["text"], prompt_tokens=ctx.q.ids(sid), checks=tests, **ans)

        base = decision(p["base"], gold=g, literal=w)
        source = decision(p["source"], gold=w)
        f2 = decision(p["f2"], literal=w) if p["f2"] else None
        n = base["checks"]["literal"]["eligible"]
        i = base["checks"]["gold"]["eligible"] and source["checks"]["gold"]["eligible"]
        if n:
            natural.append(u)
        if i:
            induced.append(u)
        if f2 and f2["checks"]["literal"]["eligible"]:
            f2_subjects.add(u.subject)
        decisions.append(dict(unit=u.id, subject=u.subject, base=base, source=source, f2=f2, eligible_N=n, eligible_I_o=i))
    subjects = {u.subject for u in natural}
    gate_passed = len(subjects) >= e.origin.min_subjects
    for r in decisions:
        r.update(admit_N=gate_passed and r["eligible_N"], admit_I_o=gate_passed and r["eligible_I_o"])
    audit = out / "origin_screen.jsonl"
    write_jsonl(audit.with_suffix(".tmp"), decisions)
    audit.with_suffix(".tmp").replace(audit)
    write_json(out / "origin_screen.json", dict(candidates=len(planned), natural=len(natural), subjects=len(subjects),
               induced=len(induced), induced_subjects=len({u.subject for u in induced}),
               f2_subjects=len(f2_subjects), min_subjects=e.origin.min_subjects, gate_passed=gate_passed))
    if not gate_passed:
        return
    groups = defaultdict(list)
    for u in natural:
        groups[u.subject].append(u)
    chosen = [g[i] for i in range(3) for g in groups.values() if len(g) > i][:e.origin.natural_limit]
    for i, d in ctx.qualified_donors((u.data["donor_order"] for u in chosen), 1):
        u = chosen[i]
        P(u)["donor"], u.data["missing"] = d, None
        yield replace(u, columns=u.columns | {"margin_stratum": "origin_N"})
    rp, sp = (out / n for n in ("rows.jsonl", "scores.jsonl"))
    if not rp.is_file():
        return
    cuts = list(e.margin_sampling.cuts)
    native = list(write_trials(table.read(rp, "rows"), induced=False, scores=table.read(sp, "scores"), origin=True))
    margins = np.array([r["pre"] for r in native if np.isfinite(r["pre"])])
    index = margin_bins(margins, cuts)
    bins = [margins[index == b].tolist() for b in range(len(cuts) + 1)]
    roster = dict(cuts=cuts, covered_subjects=[[] for _ in bins],
                  native_bin_centers=[float(np.median(xs)) if xs else None for xs in bins])
    cell = lambda u: (u.subject, u.columns["form"], u.columns["stratum"])
    shared = {cell(u) for u in chosen}
    targets = {(cell(u), *u.labels.values()) for u in chosen}
    induced.sort(key=lambda u: ((cell(u), *u.labels.values()) not in targets, cell(u) not in shared, u.subject not in subjects))
    yield from margin_units(ctx, e, induced, out, roster)


def run(cfg, out):
    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run, load_model(cfg.model))
    q = Questions(fr.model, fr.materials, name_caches=fr.caches) if e.get("origin") else fr.questions
    ctx = Context(cfg, frames=fr, questions=q)
    sites = induction_sites(e, fr.sites["band"])
    maps = _band_maps(fr, e.inputs.decoder)
    engine = dict(native=False, max_new=e.max_new, stop_text=fr.questions.stop_text, batch=e.batch, score_chunk=None, prefix=0)
    def schedule():
        planned = units(ctx, e, maps, sites)
        if e.get("origin"):
            ctx.batch = e.origin.screen_batch
            return origin_units(ctx, e, planned, out)
        if e.get("margin_sampling") is None:
            return planned
        if not e.inputs.roster or len(sites) != 1 or sites[0]["operator"] != "date_token":
            raise ValueError("margin sampling requires a frozen roster and one date-token induction site")
        return margin_units(ctx, e, planned, out)

    study = Study(e.name, schedule, lambda u: arms(fr.model, q, u, e),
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
