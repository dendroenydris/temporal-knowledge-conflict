"""Surface-form and head-route interchanges of frozen time frames."""
from __future__ import annotations

import re
from collections import defaultdict
from functools import cache, lru_cache
from itertools import combinations, product, zip_longest
from pathlib import Path

from omegaconf import OmegaConf

from src.core.predicates import known_at, unique_holder
from src.data.prompts import OFFSETS, OFFSET_FORMS, YEARS_BEFORE_FORM, form_spec, form_text
from src.interventions import capture, prompt_positions, record_heads
from src.methods.controls import matched
from src.study.plans import require
from src.study.arms import heads, interchange
from src.study import units as su
from src.study.runner import Study, Unit, run_info, run_study, unit_rows
from src.utils.formats import read_json
from src.utils.hashing import seeded_key, seeded_order

RESOLVED = "resolved-answer-compatible"
COLUMNS = {"panel": str, "variant": str, "site": str, "label": str, "pair_group": str}
CALIBRATION_GRID = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


class Questions(su.Questions):
    def add(self, state, spec, *, literal_only=False):
        if spec["form"] == "digit":
            return state
        text, lit = form_text(self.rows[state], spec)
        if literal_only:
            end = text.index(lit["Y"]) + len(lit["Y"])
            lit["Y"] = (end - len(str(spec["literal_year"])), end)
        key = seeded_key(text, "literal") if literal_only else seeded_key(text)
        sid = f"{state}|{key[:16]}"
        if sid not in self.rows:
            self._pos[sid] = prompt_positions(self.model, "P1", self.answer.question(text), lit, self.read_span)
            self.rows[sid] = self.rows[state]
        return sid

    def R(self, sid):
        p = self.pos(sid)
        return list(range(max(p.year + p.reference + p.subject) + 1, p.final + 1))


def histories(frames):
    """Labelled years of each history, in the subject folds of the frozen frames."""
    return {h: {int(r.time): (r.id, r.holder) for r in g.itertuples()}
            for h, g in frames.known.states(where=[unique_holder, known_at]).groupby("history", sort=True)}


def offsets(years):
    for literal, (form, sign), k in product(years, zip(OFFSET_FORMS, (1, -1)), OFFSETS):
        y = literal + sign * k
        if y in years and years[y][1] != years[literal][1]:
            yield form, literal, k, y


def wording_probe_subjects(years_by_history, subjects, count, *key):
    """Hold out subjects with an offset between two of at least three elicited values."""
    support = {subjects[h] for h, ys in years_by_history.items()
               if len({g for _, g in ys.values()}) >= 3 and any(offsets(ys))}
    return set(seeded_order(support, *key)[:count])


def event_allowed(event, row):
    def norm(text):
        return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip().removeprefix("the ")

    name = norm(row["subject_surface"])
    return (row["subject_id"] not in event["entity_qids"] and name not in {norm(e) for e in event["entities"]}
            and name not in norm(event["text"]))


def event_year(text):
    """Accept a single four-digit date, also with punctuation or a newline explanation."""
    match = re.fullmatch(r"[\W_]*(\d{4})(?:[\W_]*|[ \t]*\n.*)", text, re.DOTALL)
    return int(match[1]) if match and len(re.findall(r"(?<!\d)\d{4}(?!\d)", text)) == 1 else None


def retained_events(q, e):
    events = OmegaConf.to_container(OmegaConf.load(e.inputs.events).events)
    if not e.requalify:
        return [{**event, "model_year": event["true_year"]} for event in events]
    questions = [text for v in events for text in
                 (f'Give the year of this event: {v["text"]}. Reply with only the year.',
                  f'What was the calendar year of the following event: {v["text"]}? Give only the four-digit year.')]
    answers = q.model.generate([q.model.tokenize(t) for t in questions], e.probe_max_new, batch_size=e.batch)
    return [{**event, "model_year": y} for event, a, b in zip(events, answers[::2], answers[1::2])
            if a.stopped and b.stopped and not (a.forbidden_token or b.forbidden_token)
            and (y := event_year(a.text)) is not None and 1990 <= y <= 2024 and y == event_year(b.text)]


def wordings(q, pool, events, e):
    """Choose each wording on probe subjects by their mean resolved-holder hit rate."""
    probes = {}
    for h, years in pool.items():
        row = q.rows[next(iter(years.values()))[0]]
        options = [form_spec(f, l, k, w) for form, l, k, _ in offsets(years)
                   for f in ((form, "F2") if form == YEARS_BEFORE_FORM else (form,)) for w in (0, 1)]
        options += [form_spec("F4", event=v, wording=w) for v in events if v["model_year"] in years
                    and event_allowed(v, row) for w in (0, 1)]
        for spec in options:
            sid, gold = years[spec["resolved_year"]]
            probes[q.add(sid, spec)] = (spec["form"], spec["wording"], row["subject_id"], gold)
    got = su.native_answers(q, probes, max_new=e.probe_max_new, batch=e.batch)
    values = defaultdict(lambda: defaultdict(list))
    for sid, (form, wording, subj, gold) in probes.items():
        a = got[sid]
        if a["done"] and not a.get("missing"):
            values[form, wording][subj].append(a.get("identity") == gold)
    means = {k: sum(sum(xs) / len(xs) for xs in groups.values()) / len(groups) for k, groups in values.items()}
    return {f: int(means.get((f, 1), -1) > means.get((f, 0), -1)) for f in (*OFFSET_FORMS, "F2", "F4")}


class Pairs:
    def __init__(self, q, frames, e, excluded, head_routes):
        self.q, self.e, self.head_routes = q, e, head_routes
        hs = histories(frames)
        self.subject = {h: q.rows[next(iter(ys.values()))[0]]["subject_id"] for h, ys in hs.items()}
        probe = wording_probe_subjects(hs, self.subject, e.probe_subjects, e.seed, "probe")
        self.events = retained_events(q, e) if not head_routes else []
        self.wording = wordings(q, {h: ys for h, ys in hs.items() if self.subject[h] in probe}, self.events, e)
        self.hs = {h: ys for h, ys in hs.items() if self.subject[h] not in (probe | excluded)}
        self.fold = {h: frames.fold[self.subject[h]] for h in self.hs}
        self.at = defaultdict(list)
        for h, years in self.hs.items():
            for y in years:
                self.at[self.fold[h], y].append(h)

    def donors(self, h, year, literal=None, event=None):
        def compatible(d):
            ys = self.hs[d]
            return (self.subject[d] != self.subject[h]
                    and (literal is None or literal in ys and ys[literal][1] != ys[year][1])
                    and (event is None or event_allowed(event, self.q.rows[ys[year][0]])))

        return seeded_order((d for d in self.at[self.fold[h], year] if compatible(d)),
                            self.e.seed, "source", h, year, literal)[:self.e.source_candidates]

    def group(self, h, panel, form, base_year, base_spec, labels, sources):
        """All variants share the same base and are admitted only at aligned read positions."""
        q = self.q
        base, gold = self.hs[h][base_year]
        b = q.add(base, base_spec)
        labels = {"M0": gold, **labels}
        slots = []
        for d, variants in sources:
            ds = [(v, q.add(self.hs[d][sp["resolved_year"]][0], sp), sp) for v, sp in variants]
            if all(q.aligned(b, s) for _, s, _ in ds):
                slots.append([(v, s, self.hs[d][sp["resolved_year"]][1], sp,
                               self.hs[d].get(sp["literal_year"], (None, None))[1]) for v, s, sp in ds])
        if slots:
            return {"b": b, "base_spec": base_spec, "subject": self.subject[h], "fold": self.fold[h],
                    "history": h, "time": base_year, "panel": panel, "form": form, "labels": labels,
                    "slots": slots, "base_literal": self.hs[h].get(base_spec["literal_year"], (None, None))[1]}

    def plans(self, h, want):
        ys = self.hs[h]
        holder = lambda y: ys.get(y, (None, None))[1]
        digit = lambda y: form_spec("digit", y)
        for f, l, k, y in offsets(ys):
            conf = form_spec(f, l, k, self.wording[f])
            for b in ys:
                if want("F1A", f) and len({holder(b), holder(l), holder(y)}) == 3:
                    vs = [("conf", conf), ("cal", digit(y)), ("lex", digit(l))]
                    yield self.group(h, "F1A", f, b, digit(b), {"cal": holder(y), "lit": holder(l)},
                                     [(d, vs) for d in self.donors(h, y, l)])
            if self.head_routes:
                continue
            for d in ys:
                a = d + conf["offset"]
                if want("F1B", f) and a in ys and len({holder(d), holder(a), holder(y)}) == 3:
                    yield self.group(h, "F1B", f, y, conf, {"cal": holder(d), "add": holder(a)},
                                     [(s, [("conf", digit(d))]) for s in self.donors(h, d)])
        if self.head_routes:
            return
        refs = [(l, k) for l, k in product(ys, OFFSETS) if l - k in ys]
        for (r, i), (l, k) in product(refs, repeat=2):
            y, b, other = l - k, r - i, r - k
            separate = holder(b) not in (holder(y), holder(other))
            if want("F2ref", "F2", separate) and r != l and i != k and holder(other) and holder(other) != holder(y):
                conf = form_spec("F2", l, k, self.wording["F2"])
                yield self.group(h, "F2ref", "F2", b, form_spec("F2", r, i, self.wording["F2"]),
                                 {"cal": holder(y), "refoff": holder(other)},
                                 [(d, [("conf", conf), ("cal", digit(y))]) for d in self.donors(h, y, l)])
        for event in self.events:
            y = event["model_year"]
            if y not in ys or not event_allowed(event, self.q.rows[ys[y][0]]):
                continue
            sp = form_spec("F4", event=event, wording=self.wording["F4"])
            for b in ys:
                if holder(b) != holder(y):
                    if want("F4", "F4"):
                        yield self.group(h, "F4", "F4", b, digit(b), {"model_year": holder(y)},
                                         [(d, [("conf", sp), ("cal", digit(y))]) for d in self.donors(h, y, event=event)])
        for b in ys:
            for l, y in combinations((t for t in ys if holder(t) != holder(b)), 2):
                if want("lexrole", "lexrole") and holder(l) != holder(y):
                    specs = [(str(t), form_spec("lexrole", b, record=t)) for t in (l, y)]
                    g = self.group(h, "lexrole", "lexrole", b, digit(b), {"lit": holder(l), "lit_other": holder(y)},
                                   [(d, specs) for d in self.donors(h, b)])
                    if g:
                        yield {**g, "lex_other_year": y}

    def groups(self):
        """One history per recipient and panel, with at most one base group for each wording form."""
        chosen, offset_history, lexical = {}, {}, set()
        for h in seeded_order(self.hs, self.e.seed, "history"):
            subject = self.subject[h]

            def want(panel, form, separate=False):
                if panel == "F1A" and offset_history.get(subject, h) != h:
                    return False
                if panel == "F1B" and offset_history.get(subject) != h:
                    return False
                if panel == "lexrole" and len(lexical) >= 40:
                    return False
                previous = chosen.get((subject, panel, form))
                return previous is None or (separate and not previous["separate_native"])

            for g in filter(None, self.plans(h, want)):
                panel = g["panel"]
                if panel == "F1A":
                    offset_history[subject] = h
                if panel == "lexrole":
                    lexical.add(subject)
                g["separate_native"] = g["labels"]["M0"] not in (g["labels"].get("refoff"), g["labels"].get("cal"))
                chosen[subject, panel, g["form"]] = g
        return list(chosen.values())


def qualified(q, groups, e, head_routes):
    """Requalify digit twins and choose a common source for all variants of a group."""
    needed = [sid for g in groups for sid in [g["b"], *(s for slot in g["slots"] for _, s, _, _, _ in slot)]]
    native = su.native_answers(q, needed, max_new=e.max_new, batch=e.batch) if e.requalify else {}

    def valid(sid, gold, spec):
        if not e.requalify:
            return True
        row = native[sid]
        return row["done"] and not row.get("missing") and (spec["form"] != "digit" or row["identity"] == gold)

    def stratum(sid, gold, literal):
        identity = native[sid].get("identity") if e.requalify else gold
        return (RESOLVED if gold != literal and identity == gold else
                "literal_error" if gold != literal and identity is not None and identity == literal else "unresolved")

    counts, head_groups = defaultdict(set), defaultdict(lambda: defaultdict(list))
    for g in groups:
        b, gold = g["b"], g["labels"]["M0"]
        cell = g["panel"], g["form"]
        subjects = counts[cell]
        if e.limit and len(subjects) >= e.limit and g["subject"] not in subjects:
            continue
        if not valid(b, gold, g["base_spec"]):
            continue
        slots = []
        for i, slot in enumerate(g["slots"]):
            if not all(valid(s, a, spec) for _, s, a, spec, _ in slot):
                continue
            if g["panel"] == "F1B":
                st = stratum(b, gold, g["base_literal"])
            else:
                _, s, a, _, l = slot[0]
                st = stratum(s, a, l)
            if not head_routes or st == RESOLVED:
                slots.append((i, slot, st))
        slots.sort(key=lambda x: x[2] != RESOLVED)
        if head_routes and not e.limit:
            head_groups[g["subject"]][g["form"]].extend((g, i, slot, st) for i, slot, st in slots)
            continue
        for i, slot, st in slots[:1]:
            subjects.add(g["subject"])
            yield g, i, slot, st
    for forms in head_groups.values():
        rounds = zip_longest(*(forms[f] for f in sorted(forms)))
        yield from [g for round_ in rounds for g in round_ if g is not None][:e.source_candidates]


def make_unit(q, g, i, item, st):
    variant, source, holder, spec, _ = item
    labels = {**g["labels"], "MA": holder}
    if g["panel"] == "lexrole" and int(variant) == g["lex_other_year"]:
        labels["lit"], labels["lit_other"] = labels["lit_other"], labels["lit"]
    b = g["b"]
    group = f'{g["panel"]}|{g["form"]}|{g["history"]}|{g["time"]}|{i}'
    candidates = list(dict.fromkeys(x for x in labels.values() if x))
    return Unit(f"{group}|{variant}", g["subject"], q.ids(b), dict(zip(candidates, q.conts(b, candidates))), labels,
                {"panel": g["panel"], "variant": variant, "pair_group": group, "stratum": st, "form": g["form"],
                 "history": g["history"], "fold": g["fold"], "time": g["time"], "source_time": spec["resolved_year"],
                 "source_unit": source}, {"b": b, "d": source})


def _frame_arm(q, u, name, B, states):
    d, pos = u.data["d"], q.R(u.data["b"])
    return interchange(name, B, {l: states(d, l) for l in B}, pos, label="MT",
                       layer=",".join(map(str, sorted(B))), site=name.split("@")[1].split(":")[0])


def head_arm(q, u, selected, zs, strength, name):
    b, d = u.data["b"], u.data["d"]
    pos = q.R(b)
    source, base = zs(d), zs(b) if strength != 1 else None
    z = [(l, h, pos, source[l, h] if base is None else base[l, h].lerp(source[l, h], strength)) for l, h in selected]
    return heads(name, {"z": z, "year": list(q.pos(b).year)}, heads="S_PP", strength=strength)


def match_strength(q, u, selected, zs, frame, read, engine, info):
    """Match the calendar twin's hit first, then its calendar-minus-native continuation margin."""
    trials = [head_arm(q, u, selected, zs, a, f"trial/{a}") for a in CALIBRATION_GRID]
    st = Study("calibration", lambda: [u], lambda _: [frame, *trials], read, COLUMNS, {**engine, "native": False})
    rows, scores = unit_rows(q.model, st, u, info)
    bank = {(s["i"], s["candidate"]): s["value"] for s in scores}
    cal, base = u.labels["cal"], u.labels["M0"]

    def response(i):
        r = rows[i]
        hit = None if r.get("missing") else r.get("identity") == cal
        return hit, bank[i, cal] - bank[i, base]

    target_hit, target_margin = response(0)
    ranked = [(hit != target_hit, abs(margin - target_margin), a)
              for i, a in enumerate(CALIBRATION_GRID, 1) for hit, margin in [response(i)]]
    return min(ranked)[2]


def restricted_frames(cfg, out, frames):
    """Fit the star frame inside the chosen heads' output space, using the interchange schedule."""
    from src.methods import das as fr
    from src.studies import time_frame as tf

    e = OmegaConf.create(frames.config)
    e.inputs.frames_run = cfg.study.inputs.frames_run
    e.inputs.heads = cfg.study.inputs.heads
    e.heads = {"name": "S_PP", "draws": 0}
    e.frames = [{"label": "MT", "site": "star", "restrict": ["S_PP"]}]
    e.fit.futility = False
    tf.fit_frames(tf.Context(OmegaConf.create({"study": e}), out, model=frames.model))
    return {f: fr.load(out / "frames", f"{frames.frame_id('star', f)}-S_PP")[0] for f in (0, 1)}


def run(cfg, out: Path):
    from src.models import load_model

    e, model = cfg.study, load_model(cfg.model)
    frames = su.FramesRun(e.inputs.frames_run, model)
    q = Questions(model, frames.materials, name_caches=frames.caches)
    selection = read_json(e.inputs.heads)["chosen"] if e.get("head_routes") else {}
    head_routes = bool(e.get("head_routes"))
    if head_routes and not selection.get("heads"):
        raise ValueError("head_routes requires a nonempty head selection")
    selected = [tuple(h) for h in selection.get("heads", [])]
    pairs = Pairs(q, frames, e, set(selection.get("dev", [])), head_routes)
    units = [make_unit(q, g, i, item, st) for g, i, slot, st in qualified(q, pairs.groups(), e, head_routes) for item in slot]
    require(units, f"{e.name} pair")
    sites = ("band", "star") if head_routes else ("band",)
    bases = {f: {f"MT@{site}": frames.bases(site, f) for site in sites} for f in (0, 1)}
    if head_routes:
        for f, B in restricted_frames(cfg, out, frames).items():
            bases[f]["MT@star:S_PP"] = B
    for f in {1 - u.columns["fold"] for u in units}:
        for name, B in bases[f].items():
            if not B:
                raise ValueError(f"missing frame {name} in training fold {f}")

    @lru_cache(maxsize=16)
    def hidden(sid):
        return dict(zip(layers, capture(model, [q.ids(sid)], q.R(sid), layers=layers)[:, 0].float().cpu()))

    @lru_cache(maxsize=16)
    def zs(sid):
        z = record_heads(model, q.ids(sid), q.pos(sid).year, q.R(sid))["Z"]
        return {(l, h): z[l][h].clone() for l, h in selected}

    def read(u, tokens, done):
        r = q.read(u.data["b"], tokens, done, extra=u.labels.values())
        if not done and not r.get("missing"):
            r["missing"] = "truncated"
        return r

    layers = sorted({l for f in bases.values() for B in f.values() if B for l in B})
    engine = {"max_new": model.new_tokens(e.max_new), "stop_text": q.stop_text, "batch": e.batch}
    info = run_info(cfg)
    calendar = {u.columns["pair_group"]: u for u in units if u.columns["variant"] == "cal"}

    @cache
    def alpha(group):
        cal = calendar[group]
        band = _frame_arm(q, cal, "MT@band", bases[1 - cal.columns["fold"]]["MT@band"], lambda s, l: hidden(s)[l])
        return match_strength(q, cal, selected, zs, band, read, engine, info)

    def arms(u):
        fs = [_frame_arm(q, u, name, B, lambda s, l: hidden(s)[l]) for name, B in bases[1 - u.columns["fold"]].items()]
        if head_routes:
            return [*fs, head_arm(q, u, selected, zs, 1.0, "heads:S_PP"),
                    head_arm(q, u, selected, zs, alpha(u.columns["pair_group"]), "heads:S_PP:matched_band")]
        a = fs[0]
        return [a, matched(a, "width", e.control_seed, name=f"{a.name}~width"), matched(a, "dose", e.control_seed)]

    run_study(model, Study(e.name, lambda: units, arms, read, COLUMNS, engine), out, info)
