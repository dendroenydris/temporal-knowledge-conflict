"""time_frame: subspace frames of the asked time fitted on cross-subject question pairs and interchanged
(variants: templates, tail removal, adapters, episodes, compound record groups)."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from functools import cached_property, lru_cache
from itertools import chain, product
from math import ceil, floor
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from src.core import table
from src.core.outcomes import hit, margin, outcome
from src.core.stats import WHERE
from src.data.history import read_support
from src.methods import das as fr
from src.methods.controls import matched
from src.methods.das import head_span
from src.scenarios.fictional import same_outside
from src.studies.time_helpers import fit_and_save
from src.study import units as su
from src.study.arms import NATIVE, Arm, heads, interchange, set_state
from src.study.runner import Study, Unit, run_info, run_study
from src.utils.hashing import seeded_key, seeded_order

COLUMNS = {"strata": list, "site": str, "label": str, "schedule": str, "source_form": str, "variant": str, "panel": str,
           "eligible": bool, "pair_group": str, "target_ids": list, "frame_width": int, "transfer_layer": bool,
           "cross_relation": bool, "default_target": bool, "support_margin": float, "time_specificity": float,
           "support_group": str}
STRATA = ("D_TJ", "MT-change", "MJ-change", "MT-noop", "S_TJ0", "S_T0J", "S_TJ4", "agree-change", "agree-noop", "in_mask")
LABELS = ("M0", "MT", "MJ", "MA")


# ---- strata, row predicates, outcomes ----

def strata(lab: dict, same_subject: bool = False) -> list[str]:
    """Strata of a pair's roles; same-subject pairs keep their year change apart ("same-subject|MT-change")."""
    M0, MT, MJ = lab.get("M0"), lab.get("MT"), lab.get("MJ")
    keys = []
    if MT:
        keys.append(("same-subject|MT-change" if same_subject else "MT-change") if MT != M0 else "MT-noop")
    if MJ:
        keys.append("MJ-change" if MJ != M0 else "MJ-noop")
    if MT and MJ:
        if MT == MJ:
            keys.append("agree-change" if MT != M0 else "agree-noop")
        else:
            keys += ["D_TJ", "S_TJ0" if MJ == M0 else "S_T0J" if MT == M0 else "S_TJ4"]
    return keys


def in_every_form(rows):
    """Units with rows in every question form of the table (pairs executed under every template)."""
    forms = rows.groupby("unit")["form"].nunique()
    return rows["unit"].map(forms == rows["form"].nunique()).fillna(False).astype(bool)


def native_correct(rows):
    """Units whose native answer names M0."""
    target = rows["labels"].map(lambda d: (d or {}).get("M0"))
    n = rows[rows["arm"].eq("native") & rows["done"].eq(True) & rows["missing"].isna() & rows["identity"].eq(target)]
    return rows["unit"].isin(set(n["unit"]))


def twins_complete(rows):
    """Units whose conf/cal/lex donor twins have band frame and dose answered with cal and lit defined."""
    lab = rows["labels"].map(lambda d: bool((d or {}).get("cal")) and bool((d or {}).get("lit")))
    ok = rows[rows["missing"].isna() & lab & rows["arm"].isin(["MT@band", "MT@band~dose"])]
    n = ok.groupby(["model", "form", "unit"])[["variant", "arm"]].apply(lambda g: len(set(zip(g["variant"], g["arm"]))))
    full = set(n[n == 6].index)
    return pd.Series([k in full for k in zip(rows["model"], rows["form"], rows["unit"])], index=rows.index)


def slots_complete(rows):
    """Units whose two donor slots are both answered at the arm (per arm; the lexical-role swap)."""
    ok = rows[rows["missing"].isna() & rows["labels"].map(lambda d: bool((d or {}).get("lit_other")))]
    n = ok.groupby(["model", "unit", "arm"]).size()
    full = set(n[n == 2].index)
    return pd.Series([(m, u, a) in full for m, u, a in zip(rows["model"], rows["unit"], rows["arm"])], index=rows.index)


WHERE.update({s: (lambda st: lambda rows: rows["strata"].map(lambda s: st in (s or ())).astype(bool))(s) for s in STRATA})
WHERE.update(every_form=in_every_form, native_correct=native_correct, twins_complete=twins_complete,
             slots_complete=slots_complete, base_eligible=lambda rows: rows["eligible"].fillna(False).astype(bool))
WHERE["adapter_eligible"] = lambda rows: WHERE["base_eligible"](rows) | rows["adapter"].eq("base")   # base rows: references


@outcome
def hit_difference(rows, scores, a, b):
    """hit:a - hit:b (the answer follows role a rather than role b)."""
    return hit(rows, scores, a) - hit(rows, scores, b)


@outcome
def miss(rows, scores, role):
    """1 - hit:role (the answer no longer names the role's candidate)."""
    return 1.0 - hit(rows, scores, role)


@outcome
def cue_target_hit(rows, scores):
    """A completed singleton in the intended holder set, among all observed generations."""
    target = rows["target_ids"]
    hit = pd.Series([float(x in (ids or ())) for x, ids in zip(rows["identity"], target)], index=rows.index)
    hit = hit.where(rows["done"].fillna(False).astype(bool) & rows["missing"].isna(), 0.0)
    return hit.where(target.notna() & (rows["missing"].isna() | rows["missing"].eq("collision")))


def active_known_cue(rows):
    native = rows[rows["panel"].eq("cue") & rows["arm"].eq("native")]
    active = native[native["missing"].isna() | native["missing"].eq("collision")]
    active = active[cue_target_hit(active, None).eq(0)]
    keys = ["model", "form", "unit"]
    return rows["eligible"].eq(True) & pd.MultiIndex.from_frame(rows[keys]).isin(pd.MultiIndex.from_frame(active[keys]))


WHERE.update(active_known_cue=active_known_cue, dated_source=lambda rows: rows["source_form"].isna())


# ---- units ----

def frame_pairs(K, cfg, *, training=False, folds=None) -> list[dict]:
    """Pairs of correctly answered states in the same fold."""
    t = K.table
    held_years = set(cfg.get("training_exclude_years", ()))
    cross = cfg.get("cross_relation", False) and not training
    same_history = cfg.get("same_history", False) and not training
    cor = defaultdict(dict)
    for r in t[(t["relation"] == "asked") & t["holder"].notna()].itertuples():
        cor[r.history][int(r.time)] = (r.holder, r.id)
    named = {h: {g for g, _ in v.values()} for h, v in cor.items()}
    ep, episode = defaultdict(set), {}
    for r in t[t["episode"].notna()].itertuples():
        ep[(r.history, int(r.episode))].add(r.holder)
        episode[(r.history, int(r.time))] = int(r.episode)
    valid_episode = {k: next(iter(g)) for k, g in ep.items() if len(g) == 1 and None not in g}
    subj, rel = dict(zip(t["history"], t["subject"])), dict(zip(t["history"], t["relation_pid"]))
    fold = folds if folds is not None else su.subject_folds(set(subj.values()), cfg.key, partition=cfg.get("partition"))
    donors = defaultdict(lambda: defaultdict(list))
    group = lambda h: (None if cross else rel[h], fold[subj[h]])
    for h, v in cor.items():
        for y in v:
            if not training or y not in held_years:
                donors[group(h)][y].append(h)
    out, eligible = [], defaultdict(list)
    quota_unit = cfg.get("quota_unit", "base")
    for hb in sorted(cor):
        sb, f = subj[hb], fold[subj[hb]]
        for Tb, (M0, b) in sorted(cor[hb].items()):
            cand = eligible[sb if quota_unit == "recipient" else b] if not training else out
            for Td in sorted(donors[group(hb)].keys() - {Tb}):
                MT = cor[hb].get(Td, (None,))[0]
                for hd in donors[group(hb)][Td]:
                    same = subj[hd] == sb
                    across = rel[hd] != rel[hb]
                    if same and (not same_history or hd != hb or MT in (None, M0)):
                        continue
                    MA, d = cor[hd][Td]
                    j = episode.get((hd, Td))
                    g = valid_episode.get((hb, j))
                    MJ = g if g in named[hb] and (not cfg.get("valid_donor_episode") or (hd, j) in valid_episode) else None
                    if (MT is None and MJ is None) or (not same and MA in (M0, MT, MJ)):
                        continue
                    lab = {k: v for k, v in zip(LABELS, (M0, MT, MJ, MA)) if v}
                    ss = ["same-subject"] if same else strata(lab)
                    if "MT-change" in ss:
                        if across:
                            ss.append("xrel-MT-change")
                        if Td in held_years:
                            ss.append("Hout-MT-change")
                    cand.append({"id": f"{b}<{d}", "b": b, "d": d, "recipient": sb, "fold": f, "Tb": Tb, "Td": Td,
                                 "labels": lab, "strata": ss, "cross_relation": across})
    if training:
        return out
    draw_key = cfg.get("draw_key", cfg.key)
    for cand in eligible.values():
        chosen = {}
        for st, q in cfg.quota.items():
            ordered = sorted((p for p in cand if st in p["strata"]), key=lambda p: seeded_key(draw_key, st, p["id"]))
            for p in ordered[:q]:
                chosen.setdefault(p["id"], p)
        out.extend(chosen.values())
    if cap := cfg.get("eval_cap"):
        recipients = defaultdict(set)
        for p in out:
            for st in p["strata"]:
                recipients[st].add(p["recipient"])
        thin = set(cap.keep_strata) | {st for st, ss in recipients.items() if len(ss) < cap.min_recipients}
        fixed = [p for p in out if thin.intersection(p["strata"])]
        bulk = per_recipient(out, draw_key, "evalcap", int(cap.per_recipient), lambda p: not thin.intersection(p["strata"]))
        return sorted(fixed + bulk, key=lambda p: p["id"])
    return out



def per_recipient(pairs, key, tag, n, keep) -> list[dict]:
    """At most n pairs per recipient satisfying keep, in a seeded order."""
    count, out = defaultdict(int), []
    for p in sorted(pairs, key=lambda p: seeded_key(key, tag, p["id"])):
        if count[p["recipient"]] < n and keep(p):
            out.append(p)
            count[p["recipient"]] += 1
    return out


def schedule(pairs, label, n, batch, key, *tag) -> list[list[dict]]:
    """n batches mixing 2/3 change pairs and 1/3 no-op pairs, cycling in seeded order."""
    pool = sorted((p for p in pairs if p["labels"].get(label)), key=lambda p: seeded_key(key, *tag, p["id"]))
    chg = [p for p in pool if p["labels"][label] != p["labels"]["M0"]]
    noop = [p for p in pool if p["labels"][label] == p["labels"]["M0"]]
    if not chg:
        return []
    ci = ni = 0
    out = []
    for i in range(n):
        nc = batch if not noop else round(batch * 2 / 3 * (i + 1)) - round(batch * 2 / 3 * i)
        out.append([chg[(ci + j) % len(chg)] for j in range(nc)] + [noop[(ni + j) % len(noop)] for j in range(batch - nc)])
        ci, ni = ci + nc, ni + batch - nc
    return out


def _study(e, model, q, units, arms, read=None, **engine) -> Study:
    """A study whose answers are read as the unit's base question (`data.pair.b`, else the unit id)."""
    read = read or (lambda u, tokens, done: q.read(u.data["pair"]["b"] if "pair" in u.data else u.id, tokens, done,
                                                     extra=u.labels.values()))
    return Study(e.name, units, arms, read, COLUMNS,
                 engine or {"max_new": model.new_tokens(int(e.max_new)), "stop_text": q.stop_text, "batch": int(e.batch)})


def _unit(q, p, **columns) -> Unit:
    ids = list(dict.fromkeys(p["labels"].values()))
    return Unit(id=columns.pop("id", p["id"]), subject=p["recipient"], prompt=q.ids(p["b"]),
                candidates=dict(zip(ids, q.conts(p["b"], ids))), labels=p["labels"], columns=columns, data={"pair": p})


# ---- context ----

class Context:
    """Model, known states, pairs, questions per form, states and frames of one run."""

    def __init__(self, cfg: DictConfig, out: Path, model=None):
        from src.models import load_model
        e = self.e = cfg.study
        self.out, self.model = out, model if model is not None else load_model(cfg.model)
        sites = OmegaConf.to_container(e.sites) if e.get("sites") else su.frames_config(e.inputs.frames_run)["sites"]
        self.sites = {k: (list(v) if not isinstance(v, int) else [int(v)]) for k, v in sites.items()}
        self.q, self.forms, self._frames, self._states = {}, OmegaConf.to_container(e.forms), {}, {}
        self.native = {}
        self.frames_dir = Path(e.inputs.get("frames_run") or out) / "frames"

    @cached_property
    def K(self):
        return su.known(list(self.e.inputs.materials), self.e.inputs.labels)

    @cached_property
    def frame_config(self):
        run = self.e.inputs.get("frames_run")
        return OmegaConf.create(su.frames_config(run)) if run and (Path(run) / "manifest.json").is_file() else self.e

    @cached_property
    def folds(self):
        spec = self.frame_config.pairs
        return su.subject_folds(self.K.table["subject"], spec.key, partition=spec.get("partition"))

    @cached_property
    def pairs(self):
        q = self.questions(self.e.form)
        pairs = frame_pairs(self.K, self.e.pairs, folds=self.folds)
        return self.qualified_pairs([p for p in pairs if q.aligned(p["b"], p["d"])])

    def qualified_pairs(self, pairs):
        """Both endpoints must still yield their planning answers on a fresh native read."""
        if not self.e.get("requalify_pairs"):
            return pairs
        missing = {p[k] for p in pairs for k in ("b", "d")} - self.native.keys()
        got = su.native_answers(self.questions(self.e.form), sorted(missing),
                                max_new=self.model.new_tokens(self.e.max_new), batch=self.e.batch)
        self.native.update(got)
        return [p for p in pairs if all(not self.native[p[k]].get("missing")
                and self.native[p[k]].get("identity") == p["labels"][role]
                and self.native[p[k]].get("relation") == "correct" for k, role in (("b", "M0"), ("d", "MA")))]

    def questions(self, form) -> su.Questions:
        from src.data.prompts import load_templates

        form = self.forms.get(form, {}).get("reuse", form)
        if form not in self.q:
            f = self.forms.get(form)
            cue = None if f is not None else load_templates(self.e.forms_config)["forms"][form]
            f = f if f is not None else self.forms[self.e.form]
            self.q[form] = su.Questions(self.model, list(self.e.inputs.materials), template=f.get("template", "P1"),
                                        instruction=f.get("instruction"), read=f.get("read", "after_time"),
                                        year=f.get("year", "digits"), cue=cue, name_caches=list(self.e.name_caches))
        return self.q[form]

    def states(self, form, sids) -> su.States:
        form = self.forms.get(form, {}).get("reuse", form)
        if form not in self._states:
            self._states[form] = su.States(self.out / "states" / form)
        st = self._states[form]
        need = [s for s in dict.fromkeys(sids) if not st.has(s)]
        if need:
            st = su.States.capture(self.model, self.questions(form), sorted(set(need) | set(st.idx["rows"])),
                                   sorted({l for v in self.sites.values() for l in v}), self.out / "states" / form,
                                   batch=int(self.e.batch))
        self._states[form] = st
        return st

    def frame(self, fid):
        """A frame fitted in this run (frames inside head write spaces) or in the frames run."""
        if fid not in self._frames:
            own = fr.load(self.out / "frames", fid)
            self._frames[fid] = own if own[0] is not None else fr.load(self.frames_dir, fid)
        return self._frames[fid]

    @cached_property
    def head_selection(self):
        path = self.e.inputs.get("heads")
        return json.loads(Path(path).read_text())["chosen"] if path else {}

    def head_sets(self) -> dict:
        """Chosen heads, their layer-matched draws and any prespecified sets."""
        from src.interventions.heads import layer_matched_draws

        e, c = self.e, self.head_selection
        out = {e.heads.name: [tuple(h) for h in c["heads"]], **{
            f"random_set/{j}": [tuple(h) for h in d]
            for j, d in enumerate(c["draws"][:int(e.heads.draws)])}} if c else {}
        for name, fixed in (e.heads.get("fixed") or {}).items() if e.get("heads") else ():
            out[name] = [tuple(h) for h in fixed]
            n = self.model.hf_model.config.get_text_config().num_attention_heads
            draws = layer_matched_draws(fixed, n, int(e.heads.draws), e.pairs.key, name)
            out.update({f"{name}~random_set/{j}": draw for j, draw in enumerate(draws)})
        return out

    def span(self, name) -> torch.Tensor:
        """Orthonormal basis [d, k] of the o_proj columns of a head set (its write space)."""
        lm, hd = self.model, self.model.hf_model.config.get_text_config().head_dim
        W = [(lm.layers[l].self_attn.o_proj.weight[:, h * hd:(h + 1) * hd].detach().float().cpu(), 0) for l, h in self.head_sets()[name]]
        return head_span(W, hd).float()


def frame_id(label, site, fold, seed, schedule=None):
    return f"{label}@{site}-f{fold}-s{seed}" + (f"-{schedule}" if schedule else "")


def inventory(e) -> list[dict]:
    """Every frame fit: label, site, fold, seed, schedule, shared labels and head-span restriction."""
    out = []
    for item in e.frames:
        labels = [item.label] if isinstance(item.label, str) else list(item.label)
        sites = [item.site] if isinstance(item.site, str) else list(item.site)
        sch = item.get("schedule")
        for site, f, seed, lab, r in product(sites, item.get("folds", (0, 1)), item.get("seeds", [e.fit.seed]),
                                             labels, item.get("restrict") or [None]):
            out.append({"label": lab, "site": site, "fold": int(f), "seed": int(seed), "schedule": sch,
                        "shared": labels if sch else [lab], "schedule_label": item.get("schedule_label", lab),
                        "restrict": r, "evaluate": item.get("evaluate", True),
                        "id": frame_id(lab, site, f, seed, sch) + (f"-{r.replace('/', '')}" if r else "")})
    return out


# ---- fit ----

def fit(cfg: DictConfig, out: Path) -> None:
    if cfg.study.get("scenario") == "record_group":
        return compound_fit(cfg, out)
    fit_frames(Context(cfg, out))


def fit_schedule(pairs, fit, key, fold, family, seed, labels, schedule_label, aligned):
    """One full-size training schedule and agreement-only development set for the fitted labels."""
    pool = [p for p in pairs if p["fold"] == fold and all(p["labels"].get(lab) for lab in labels)
            and aligned(p["b"], p["d"])]
    recipients = seeded_order({p["recipient"] for p in pool}, key, "dev", family, fold)
    n = len(recipients)
    dev_n = min(max(ceil(fit.get("dev_fraction", 0) * n), fit.get("dev_min", fit.get("dev_subjects", 0))),
                floor(fit.get("dev_cap", 1) * n))
    dev = set(recipients[:dev_n])
    changes, noops = [], []
    cap = int(fit.get("dev_change", 16))
    by = defaultdict(list)
    for p in pool:
        if p["recipient"] in dev and len({p["labels"][lab] for lab in labels}) == 1:
            by[p["recipient"]].append(p)
    for s in recipients[:dev_n]:
        ranked = sorted(by[s], key=lambda p: seeded_key(key, "devpair", family, p["id"]))
        changes.extend([p for p in ranked if p["labels"][schedule_label] != p["labels"]["M0"]][:cap])
        noops.extend([p for p in ranked if p["labels"][schedule_label] == p["labels"]["M0"]][:fit.get("dev_noop", 8)])
    train = [p for p in pool if p["recipient"] not in dev]
    return schedule(train, schedule_label, int(fit.updates), int(fit.batch), key, family, fold, seed), changes, noops


def fit_frames(ctx: Context) -> None:
    out = ctx.out
    e, q = ctx.e, ctx.questions(ctx.e.form)
    aligned = lru_cache(maxsize=None)(q.aligned)
    items = inventory(e)
    exists = lambda i: any((d / f"{i['id']}.json").exists() for d in (ctx.frames_dir, out / "frames"))
    candidates = [i for i in items if not exists(i)]
    if not candidates:
        return
    source = ctx.frame_config
    fit = OmegaConf.merge(source.fit, e.fit)
    pairs = ctx.qualified_pairs(frame_pairs(ctx.K, source.pairs, training=True, folds=ctx.folds))

    @lru_cache(maxsize=None)
    def plan(family, fold, seed, labels, schedule_label):
        return fit_schedule(pairs, fit, source.pairs.key, fold, family, seed, labels, schedule_label, aligned)

    groups = [(item, plan(item["schedule"] or f"{item['label']}-{item['site']}", item["fold"], item["seed"],
                          tuple(item["shared"]), item["schedule_label"])) for item in candidates]
    states = ctx.states(e.form, [p["d"] for _, (batches, ch, no) in groups for g in (*batches, ch, no) for p in g])
    for item, (batches, change, noop) in groups:
        fid, layers, label = item["id"], ctx.sites[item["site"]], item["label"]
        example = lambda p, label=label, layers=layers: {
            "prompt": q.ids(p["b"]), "cont": q.conts(p["b"], [p["labels"][label]])[0], "positions": q.R(p["b"]),
            "sources": {l: states.get(l, p["d"]) for l in layers}, "unit": p["recipient"]}
        span = ctx.span(item["restrict"]).to(ctx.model.device) if item["restrict"] else None
        spans = dict.fromkeys(layers, span) if span is not None else None
        fit_and_save(ctx.model, out, fid, layers, batches, example, fit, change=[example(p) for p in change],
                     every=[example(p) for p in change + noop], spans=spans, examples=sum(map(len, batches)),
                     **{k: item[k] for k in ("label", "site", "fold", "seed", "schedule", "shared", "restrict")})


# ---- run ----

def host_time_pairs(ctx, form):
    """One donor history supplies every selected target time of an undated host."""
    e, spec = ctx.e, ctx.e.host_transfer
    q, host = ctx.questions(e.form), ctx.questions(form)
    t = ctx.K.table
    folds = ctx.folds
    support = read_support(spec.support)
    known = {(r.history, int(r.time)): r.id for r in t.itertuples()}
    ids = {h: {int(y): app[0] for y in support[h].years if (h, y) in known
               and len(app := support[h].applicability(y, spec.tier)["applicable_ids"]) == 1}
           for h in set(t["history"]) & support.keys()}
    native = su.read_rows(e.inputs.labels)
    default = {r["history"]: r.get("identity") for r in native if r.get("form") == "undated" and not r.get("missing")}
    annual = {(r["history"], r["time"]): r["row"] for r in native if r.get("form") == e.form
              and r.get("state_kind") == "annual" and not r.get("excluded")}
    scores = table.read(Path(e.inputs.labels).with_name("scores.jsonl"), "scores")
    surfaces = scores[scores["row"].isin(annual.values())]
    by_row = table.score_bank(surfaces.dropna(subset=["value"]).sort_values("value"), "surface")
    by_pid = defaultdict(list)
    for h in ids:
        by_pid[support[h].property_pid].append(h)
    units = []
    for h in sorted(ids.keys() & default.keys()):
        hold, win, sid = default[h], int(spec.handover_margin), support[h].subject_id
        qualifying = {}
        for y, g in sorted(ids[h].items()):
            if all(ids[h].get(v) == g for v in range(y - win, y + win + 1)):
                qualifying.setdefault(g, y)
        wanted = sorted(g for g in qualifying if g != hold)[:int(spec.other_targets)]
        if hold in qualifying:
            wanted.append(hold)
        if len(wanted) < 2:
            continue
        years = [qualifying[g] for g in wanted]
        b0 = known[h, years[0]]
        donors = (hh for hh in by_pid[support[h].property_pid] if ids[hh] and support[hh].subject_id != sid
                  and not q.holders(b0) & q.holders(known[hh, next(iter(ids[hh]))])
                  and all(y in ids[hh] and q.aligned(known[hh, y], known[h, y], host) for y in years))
        donor = min(donors, key=lambda hh: seeded_key(e.pairs.key, "donor", h, hh), default=None)
        if donor is None:
            continue
        for g, y in zip(wanted, years):
            b, d = known[h, y], known[donor, y]
            v = by_row.get(annual.get((h, y)), {})
            others = [x for c, x in v.items() if c != g]
            units.append({"id": f"{b}<{d}", "b": b, "d": d, "recipient": sid, "fold": folds[sid],
                          "Tb": y, "Td": y, "labels": {"MT": g}, "strata": [], "host_transfer": True,
                          "default_target": g == hold,
                          "support_margin": v[g] - max(others) if g in v and others else None})
    return units


def cue_target(years, target):
    """Supported years and their holder union, or an observed former-holder spell."""
    if target is None:
        return [], None
    ids = set()
    if "former" in target:
        ys = [y for y in years if y < target["former"]]
        for y in ys:
            if y + 1 in years:
                ids.update(years[y] - years[y + 1])
    else:
        ys = [y for y in years if ("years" not in target or y in target["years"])
              and target.get("after", float("-inf")) < y < target.get("before", float("inf"))]
        for y in ys:
            ids.update(years[y])
    return ys, sorted(ids) if ys else None


def cue_pairs(ctx, q, keep=None):
    """One dated base and one same-relation, same-fold donor history per recipient for all cues."""
    e, t = ctx.e, ctx.K.table
    forms = {sf: spec for sf, spec in e.source_forms.items() if "target" in spec}
    if not forms:
        return {}
    fold = ctx.folds
    years, donors, correct = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in t.itertuples():
        row = q.rows[r.id]
        y, h = int(r.time), r.history
        ids = row["applicability"]["applicable_ids"]
        if ids:
            years[h][y] = set(ids)
            donors[r.relation_pid, fold[r.subject]].setdefault(h, (r.subject, {}))[1][y] = r.id
        if r.relation == "asked" and r.holder == r.answer:
            correct[h][y] = r.answer
    recent = set(e.cue_pairs.recipient_exclude_years)
    used, out = set(), {sf: [] for sf in forms}
    for r in sorted(t.itertuples(), key=lambda r: r.id):
        if (r.subject in used or (keep is not None and r.subject not in keep) or int(r.time) in recent
                or r.relation != "asked" or not r.holder):
            continue
        _, ref = cue_target(years[r.history], {"years": recent})
        if not ref or r.holder in ref:
            continue
        f = fold[r.subject]
        pool = donors[r.relation_pid, f]
        ranked = (h for h, (s, _) in pool.items() if s != r.subject)
        h = min(ranked, key=lambda h: seeded_key(e.pairs.key, "cue", r.id, h), default=None)
        if h is None:
            continue
        used.add(r.subject)
        source_years = pool[h][1]
        latest = max(source_years)
        for sf, spec in forms.items():
            yd = spec.get("donor_year")
            yd = latest if yd == "latest" else yd
            d = source_years.get(yd, source_years[latest])
            ys, target = cue_target(years[r.history], spec.target)
            out[sf].append({"id": f"{r.id}<{h}", "b": r.id, "d": d, "recipient": r.subject, "fold": f,
                            "Tb": int(r.time), "Td": yd,
                            "labels": {"M0": r.holder}, "strata": [], "target_ids": target,
                            "eligible": any(correct[r.history].get(y) in target for y in ys) if target else False})
    return out


def pair_arms(ctx, form, u) -> list:
    """Interchange arms of the other fold's frames, their controls, and full_state at the main site."""
    p, e, sf = u.data["pair"], ctx.e, u.data.get("source_form")
    pos, out = ctx.questions(form).R(p["b"]), []
    cue, host = "target_ids" in p, p.get("host_transfer", False)
    sites = list(e.host_transfer.sites) if host else [e.cue_pairs.site] if cue else None
    controls = e.host_transfer.controls if host else e.cue_pairs.controls if cue else e.controls
    why = "donor read span shorter than recipient" if sf and len(ctx.questions(sf).R(p["d"])) < len(pos) else None
    src = ctx.states(sf or form, [p["d"]])
    for item in inventory(e):
        if not item["evaluate"] or item["fold"] == p["fold"] or (sf and item["label"] != "MT"):
            continue
        if sites is not None and (item["site"] not in sites or item["schedule"] or item["restrict"]):
            continue
        B, unavailable = ctx.frame(item["id"])
        r = item["restrict"]
        name = f"{item['label']}@{item['site']}" + (f"-{item['schedule']}" if item["schedule"] else "") + (f":{e.heads.name}" if r else "")
        cols = dict(frame=item["id"], label=item["label"], site=item["site"], schedule=item["schedule"],
                    source="donor", source_unit=p["d"], source_form=sf, heads=r)
        if B is None and not (cue or host):
            continue
        if why or B is None:
            reason = why or unavailable
            out.append(Arm(name, op="interchange", build=lambda rec, m, reason=reason: reason, columns=cols))
            out.extend(Arm(f"{name}~{kind}", role="control", control_of=name, control_kind=kind, seed=s,
                           build=lambda rec, m, reason=reason: reason, columns=cols)
                       for kind, seeds in controls.items() for s in seeds)
            continue
        a = interchange(name, B, {l: src.get(l, p["d"])[-len(pos):] for l in B}, pos,
                        layer=",".join(map(str, sorted(B))), frame_width=sum(b.shape[0] for b in B.values()), **cols)
        if r and r.startswith("random_set/"):
            a = replace(a, name=f"{name}~{r}", role="control", control_of=name, control_kind="random_set", seed=int(r.split("/")[1]))
        out.append(a)
        overrides = e.get("site_controls", {}).get(item["site"], {}) if sites is None else {}
        actual_controls = dict(controls) | dict(overrides)
        for kind, seeds in actual_controls.items():
            out += [matched(a, kind, s, name=f"{name}~{kind}" + (f"/{s}" if kind == "width" else "")) for s in seeds]
    if host:
        dated = ctx.questions(e.form)
        b = p["b"]
        out.append(replace(NATIVE, name="dated-native", prompt=dated.ids(b),
                           candidates=dict(zip(u.candidates, dated.conts(b, u.candidates)))))
    if e.get("full_state") and not sf:
        l = ctx.sites[e.full_state][0]
        out.append(set_state(f"full_state@{e.full_state}", {l: src.get(l, p["d"])}, pos, site=e.full_state,
                             layer=str(l), source="donor", source_unit=p["d"]))
    return out


def study(ctx: Context, form: str) -> Study:
    e, q = ctx.e, ctx.questions(form)
    host = e.get("host_transfer") and form == e.host_transfer.form
    pairs = host_time_pairs(ctx, form) if host else [p for p in ctx.pairs if q.aligned(p["b"], p["d"])]
    if e.get("eval"):           # one pair of the stratum per recipient (seeded)
        pairs = per_recipient(pairs, e.pairs.key, "eval", int(e.eval.per_recipient), lambda p: e.eval.stratum in p["strata"])
    keep = set(sorted({p["recipient"] for p in pairs})[:int(e.limit)]) if e.get("limit") else None
    if keep is not None:
        pairs = [p for p in pairs if p["recipient"] in keep]
    if host:
        sources = {e.form: pairs}
    else:
        sources = {None: pairs}
        for sf, spec in (e.get("source_forms") or {}).items():
            if "per_recipient" in spec:
                sources[sf] = per_recipient(pairs, e.pairs.key, sf, int(spec.per_recipient), lambda p:
                                            "MT-change" in p["strata"] and q.aligned(p["b"], p["d"], ctx.questions(sf)))
        if e.get("cue_pairs"):
            sources.update(cue_pairs(ctx, q, keep))
    captures = defaultdict(list)
    for sf, ps in sources.items():
        source = ctx.forms.get(sf, {}).get("reuse", sf) or form
        captures[source].extend(p["d"] for p in ps)
        if sf is None:
            captures[source].extend(p["b"] for p in ps)
    for source, ids in captures.items():
        ctx.states(source, ids)

    def unit(p, sf=None):
        u = _unit(q, p, id=p["id"] + (f"|{sf}" if sf and not host else ""), history=p["b"].rsplit(":", 1)[0], fold=p["fold"], time=p["Tb"],
                  source_time=p["Td"], source_unit=p["d"], form=form, strata=p["strata"], source_form=sf,
                  cross_relation=p.get("cross_relation"))
        u.data["source_form"] = sf
        if host:
            u.columns.update(panel="time_transfer", default_target=p["default_target"],
                             support_margin=p["support_margin"])
        if "target_ids" in p:
            u.columns.update(panel="cue", target_ids=p["target_ids"], eligible=p["eligible"])
            u.data["max_new"] = int(e.cue_pairs.max_new)
        return u
    return _study(e, ctx.model, q, lambda: [unit(p, sf) for sf, ps in sources.items() for p in ps],
                  lambda u: pair_arms(ctx, form, u))


# ---- removal: the asked time removed at the chat tail ----

def tail_study(ctx: Context, spec, panel) -> Study:
    """Mean-ablated frames and head outputs at the matched chat tail, with opposite-fold references."""
    from src.data.prompts import form_spec
    from src.interventions import record_heads
    from src.studies.time_frame_forms import (Questions, event_allowed, retained_events,
                                             wording_probe_subjects, wordings)
    from src.study.plans import first_subjects

    e, digit = ctx.e, ctx.questions(ctx.e.form)
    cap = int(spec.max_new)
    q = Questions(ctx.model, list(e.inputs.materials), name_caches=list(e.name_caches))
    t = ctx.K.table
    fold = ctx.folds
    digits = {r.id: r for r in t[(t["relation"] == "asked") & t["holder"].notna()].itertuples()}
    rows = {r.id: r for r in t[t["holder"].notna()].itertuples()}
    dev = set(ctx.head_selection.get("dev", ())) if spec.exclude_dev else set()
    known = defaultdict(dict)
    for r in digits.values():
        known[r.history][int(r.time)] = (r.id, r.holder)
    subjects = {h: rows[next(iter(ys.values()))[0]].subject for h, ys in known.items()}
    probe = (wording_probe_subjects(known, subjects, e.probe_subjects, e.seed, "probe")
             if spec.get("probe", False) else set())
    options = {h: ys for h, ys in known.items() if rows[next(iter(ys.values()))[0]].subject in probe}
    events = retained_events(q, e) if any(f.get("events") for f in spec.forms.values()) else []
    wording = wordings(q, options, events, e) if events else {}
    tail = lambda name, sid: [name.ids(sid)[i] for i in name.tail(sid)]
    ref = next((tail(digit, r.id) for r in digits.values() if r.subject not in dev | probe), None)
    support, by = defaultdict(list), defaultdict(list)
    for r in sorted(rows.values(), key=lambda r: seeded_key(e.pairs.key, "removal", r.id)):
        if r.subject in dev | probe or ref is None or tail(digit, r.id) != ref:
            continue
        if r.id in digits:
            support[fold[r.subject]].append(r.id)
        for form, f in spec.forms.items():
            if f.get("events"):
                forms = [form_spec(f.kind, event=v, wording=wording.get(f.kind, 0)) for v in events
                         if v["model_year"] == r.time and event_allowed(v, q.rows[r.id])]
            else:
                forms = [form_spec(f.kind, int(r.time))] if r.id in digits else []
            by[r.subject, form].extend((q.add(r.id, sp), r.id) for sp in forms)
    needed = chain(chain.from_iterable(support.values()), (sid for ps in by.values() for sid, _ in ps))
    qualified = su.native_answers(q, needed, max_new=cap, batch=e.batch)

    def valid(sid, base):
        a = qualified[sid]
        return a["done"] and not a.get("missing") and a.get("identity") == rows[base].holder and tail(q, sid) == ref

    selected = defaultdict(dict)
    for (subj, form), candidates in by.items():
        for sid, base in [(s, b) for s, b in candidates if valid(s, b)][:int(spec.per_form)]:
            selected[(subj, form)][sid] = base
            if spec.get("dated_twins") and base in digits and valid(base, base):
                selected[(subj, e.form)][base] = base
    chosen = first_subjects([(subj, form, sid, base) for (subj, form), ps in selected.items()
                             for sid, base in ps.items()],
                            e.limit, subject=lambda t: t[0], group=lambda t: t[1])
    if not chosen:
        return _study(e, ctx.model, q, lambda: [], lambda u: [])

    support = {f: [sid for sid in xs if valid(sid, sid)][:e.removal.mean_rows] for f, xs in support.items()}
    support = {f: ss for f, ss in support.items() if ss}
    layers = sorted({l for site in spec.sites for l in ctx.sites[site]})
    st = ctx.states(e.form, [s for ss in support.values() for s in ss]) if layers else None
    mean = {f: {l: torch.stack([st.get(l, sid)[-len(ref):] for sid in ss]).mean(0) for l in layers}
            for f, ss in support.items()}
    sets = {name: hs for name, hs in ctx.head_sets().items() if (name.split("~")[0] in spec.heads
            or (e.heads.name in spec.heads and name.startswith("random_set/")))}
    hs = sorted({h for v in sets.values() for h in v})
    zmean = {}
    if hs:
        for f, ss in support.items():
            sums = {}
            for sid in ss:
                z = record_heads(ctx.model, digit.ids(sid), list(digit.pos(sid).year), digit.tail(sid))["Z"]
                for l, h in hs:
                    v = z[l][h].double().cpu()
                    sums[l, h] = sums[l, h] + v if (l, h) in sums else v
            zmean[f] = {k: (v / len(ss)).float() for k, v in sums.items()}

    def arms(u):
        g, out = 1 - u.columns["fold"], []
        sid = u.data["pair"]["b"]
        pos = q.tail(sid)
        for site in spec.sites:
            fid = frame_id("MT", site, g, e.fit.seed)
            B, _ = ctx.frame(fid)
            if B is None or g not in mean:
                continue
            a = interchange(f"ablate:MT@{site}", B, {l: mean[g][l] for l in B}, pos, frame=fid, label="MT", site=site,
                            span="tail", source="mean", layer=",".join(map(str, sorted(B))))
            out.extend([a, *[matched(a, kind, seed, name=f"{a.name}~{kind}/{seed}")
                             for kind, seeds in e.removal.controls.items() for seed in seeds]])
        for name, hs in sets.items():
            if g not in zmean:
                continue
            base = e.heads.name if name.startswith("random_set/") else name.split("~")[0]
            a = heads(f"heads:{base}", {"z": [(l, h, pos, zmean[g][l, h]) for l, h in hs],
                                       "year": list(q.pos(sid).year)},
                      heads="+".join(f"{l}.{h}" for l, h in hs), span="tail", source="mean")
            if name != base:
                draw = name.split("~")[-1]
                a = replace(a, name=f"{a.name}~{draw}", role="control", control_of=a.name,
                            control_kind="random_set", seed=int(draw.split("/")[1]))
            out.append(a)
        return out

    def unit(subj, form, sid, base):
        r = rows[base]
        p = {"id": f"{panel}|{sid}", "b": sid, "recipient": subj, "labels": {"M0": r.holder}}
        u = _unit(q, p, history=r.history, fold=fold[subj], time=int(r.time), form=form, span="tail", panel=panel)
        u.data["max_new"] = cap
        return u

    def read(u, tokens, done):
        a = q.read(u.data["pair"]["b"], tokens, done, extra=u.labels.values())
        if not done and spec.incomplete == "exclude" and not a.get("missing"):
            a["missing"] = "incomplete"
        return a

    return _study(e, ctx.model, q, lambda: [unit(*r) for r in chosen], arms, read)


# ---- adapters: the base model's time interface read under learned-fact adapters ----

def adapter_pairs(frames_run, form):
    """Same-subject, different-holder pairs from the interchange evaluation."""
    from src.utils.formats import iter_jsonl

    pairs = []
    for row in iter_jsonl(Path(frames_run) / "rows.jsonl"):
        if (row["arm"] != "native" or row.get("form") != form or row.get("source_form") or
                "same-subject" not in (row.get("strata") or [])):
            continue
        labels = row["labels"]
        if not labels.get("MT") or labels["MT"] == labels["M0"]:
            continue
        donor = row["source_unit"]
        base = row["unit"].split("<", 1)[0]
        pairs.append({"id": row["unit"], "b": base, "d": donor, "recipient": row["subject"],
                      "Tb": row["time"], "Td": row["source_time"],
                      "labels": {"M0": labels["M0"], "gold": labels["M0"], "MT": labels["MT"]}})
    if not pairs:
        from src.study.plans import NothingSelected
        raise NothingSelected("no eligible same-subject, different-holder pairs in the interchange run")
    return pairs


def adapter_study(ctx, form, pairs, adapter, block) -> Study:
    """Native base/donor answers and full-state donor writes at `adapters.sites` under one adapter."""
    from src.interventions.hooks import capture
    q, e = ctx.questions(form), ctx.e
    sites = {site: ctx.sites[site][0] for site in e.adapters.sites}
    layers = sorted(set(sites.values()))

    def arms(u):
        p = u.data["pair"]
        h = capture(ctx.model, [q.ids(p["d"])], q.R(p["d"]), layers=layers)[:, 0]
        return [Arm("donor_native", role="reference", build=NATIVE.build, prompt=q.ids(p["d"]),
                    columns={"question": p["d"], "time": p["Td"], "labels": {**p["labels"], "gold": p["labels"]["MT"]}},
                    candidates=dict(zip([p["labels"]["MT"]], q.conts(p["d"], [p["labels"]["MT"]]))))] + \
            [set_state(f"full@{site}", {l: h[layers.index(l)]}, q.R(p["b"]), site=site, layer=str(l), source="donor",
                       source_unit=p["d"]) for site, l in sites.items()]
    return _study(e, ctx.model, q, lambda: [_unit(q, p, form=form, adapter=adapter, block=block, time=p["Tb"],
                                                  source_time=p["Td"], source_unit=p["d"], question=p["b"])
                                       for p in pairs], arms)


def learned_adapter_units(ctx, order, block) -> list[Unit]:
    """Tokenize and align both year-swap directions once per training block."""
    from src.scenarios.two_holder import order_world
    from src.studies.learning import order_queries
    from src.studies.time_helpers import learned_prompt

    e, lm = ctx.e, ctx.model
    cfg = e.learned
    by_subject = defaultdict(dict)
    for q in order_queries(order, order_world(lm, order, block)):
        if q.columns.get("template") == cfg.template and q.columns.get("year_pair"):
            by_subject[q.unit][q.columns["period"]] = q
    units = []
    for subject, pair in sorted(by_subject.items()):
        if set(pair) != {0, 1}:
            continue
        questions = {i: learned_prompt(lm, p) for i, p in pair.items()}
        p, _, cp, spans = questions[0]
        d, _, dp, d_spans = questions[1]
        if spans != d_spans or cp != dp or not same_outside(p, d, spans["Y"]):
            continue
        for i in (0, 1):
            base, donor = pair[i], pair[1 - i]
            ids, conts, prefix, sites = questions[i]
            units.append(Unit(f"{base.id}<{donor.id}", subject, ids, conts,
                              {"base": base.labels["gold"], "source": donor.labels["gold"]},
                              {"block": block, "form": cfg.template, "time": base.columns["time"],
                               "source_time": donor.columns["time"], "source_unit": donor.id, "scenario": "learned_year"},
                              {"donor": questions[1 - i], "prefix": prefix, "sites": sites}))
        if e.get("limit") and len(units) >= 2 * int(e.limit):
            break
    return units


def learned_adapter_study(ctx, units, adapter) -> Study:
    """Capture and write states under the active adapter for the block's aligned questions."""
    from src.core.answer.candidates import read_closed_answer
    from src.interventions.hooks import capture

    e, lm = ctx.e, ctx.model
    cfg = e.learned
    transfer_frames = defaultdict(list)
    for site, folds in cfg.transfer_folds.items():
        layer = ctx.sites[site][0]
        for fold in folds:
            fid = frame_id("MT", site, fold, int(cfg.frame_seed))
            basis, reason = ctx.frame(fid)
            if basis is None:
                raise ValueError(f"configured transfer frame {fid} is unavailable: {reason}")
            transfer_frames[layer].append((fold, fid, basis))
    profile = adapter in cfg.profile_adapters
    layers = sorted(set(transfer_frames) | (set(cfg.layers) if profile else set()))

    def arms(u):
        ids, conts, prefix, sites = u.data["donor"]
        pos = sorted({i for site in cfg.sites for i in sites[site]} | set(sites["R"]))
        h = capture(lm, [ids + prefix], pos, layers=layers)[:, 0]
        out = [Arm("source_time", role="reference", build=NATIVE.build, prompt=ids, candidates=conts)]
        for j, layer in enumerate(layers):
            transfer = layer in transfer_frames
            use = set(cfg.sites) if profile and layer in cfg.layers else set()
            if transfer:
                use.add("R")
            for site in sorted(use):
                positions = sites[site]
                if not positions:
                    continue
                z = {layer: h[j, [pos.index(i) for i in positions]]}
                name = f"{site}-L{layer}"
                full = set_state(f"full@{name}", z, positions, site=site, layer=str(layer), source="donor",
                                 transfer_layer=transfer)
                if site == "C":
                    # Prefix terms cancel in the full score margin.
                    full = replace(full, prompt=u.prompt + u.data["prefix"],
                                   candidates={q: c[len(prefix):] for q, c in u.candidates.items()})
                out.append(full)
                if site == "R" and transfer:
                    for fold, fid, basis in transfer_frames[layer]:
                        a = interchange(f"MT@{name}-f{fold}", basis, z, positions, site=site, layer=str(layer),
                                        frame=fid, source="donor", transfer_layer=True)
                        out += [a, matched(a, "width", int(cfg.control_seed))]
        return out

    def read(u, tokens, done):
        text = lm.answer_text(tokens)
        candidates = list(u.candidates)
        identity = read_closed_answer(text, candidates, spacing_tolerant=True)["value"] if done else None
        if identity is None and done and u.data["prefix"]:
            full = lm.answer_text(u.data["prefix"] + tokens)
            identity = read_closed_answer(full, candidates, spacing_tolerant=True)["value"]
        return {"text": text, "done": done, "identity": identity}

    return _study(e, lm, None, lambda: units, arms, read, max_new=lm.new_tokens(int(cfg.max_new)),
                  batch=int(e.batch), first_divergent=True)


def run_adapters(cfg, out, ctx, form) -> None:
    """Run the base model (no block), then each saved adapter of each block."""
    from src.methods.lora import LoraRecipe, adapter_scan
    from src.study.learning import training_config

    a, info = cfg.study.adapters, run_info(cfg)
    pairs = adapter_pairs(cfg.study.inputs.frames_run, form)[:cfg.study.get("limit") or None]
    run_study(ctx.model, adapter_study(ctx, form, pairs, "base", None), out, info)
    root = Path(cfg.study.inputs.adapters)
    learned = cfg.study.get("learned")
    learned_names = learned.adapters if learned else ()
    # Older real-fact runs can contain just the checkpoint directories and a local recipe.
    if learned_names or (root / "manifest.json").is_file():
        order = training_config(root)
        recipe_params = order.recipe
    else:
        order, recipe_params = a, a.get("recipe") or {}
    adapters = list(dict.fromkeys([*a.names, *learned_names]))
    with adapter_scan(ctx.model, LoraRecipe.from_config(recipe_params), seed=int(order.get("lora_init", 20261023))) as load:
        for b in a.blocks:
            units = learned_adapter_units(ctx, order, int(b)) if learned_names else []
            for name in adapters:
                ad = root / "adapters" / f"block{b}" / name / "adapter.pt"
                load(ad if ad.exists() else root / f"block{b}" / name / "adapter.pt")
                if name in a.names:
                    run_study(ctx.model, adapter_study(ctx, form, pairs, name, int(b)), out, info)
                if name in learned_names:
                    run_study(ctx.model, learned_adapter_study(ctx, units, name), out, {**info, "adapter": name})


def adapter_reuse_units(model, pairs, block):
    """Keep both year-swap directions, with one scoring input per direction and format."""
    from src.studies.time_helpers import adapter_reuse_prompt

    units = []
    for pair in pairs:
        for form, qs in pair.items():
            context = [adapter_reuse_prompt(model, q, form) for q in qs]
            (p, pc, k, (a, b), sites), (d, dc, dk, year, ds) = context
            if ((a, b) != year or not same_outside(p, d, range(a, b))
                    or p[a:b] == d[a:b] or sites != ds or pc != dc or k != dk
                    or qs[0]["subject_id"] != qs[1]["subject_id"] or qs[0]["gold"] == qs[1]["gold"]):
                raise ValueError(f"unaligned year swap: {qs[0]['question_id']}")
            prompts = (p, d)
            for i, q in enumerate(qs):
                donor = qs[1 - i]
                units.append(Unit(f"{q['question_id']}<{donor['question_id']}", q["subject_id"],
                                  list(prompts[i]), {h: [c[k]] for h, c in pc.items()},
                                  {"base": q["gold"], "source": donor["gold"]},
                                  {"block": block, "form": form, "time": q["year"], "source_time": donor["year"]},
                                  {"prompts": prompts, "direction": i, "sites": sites}))
    return units


def adapter_reuse_study(ctx, units, frames) -> Study:
    """Capture each format's two endpoints once and reuse them across arms and directions."""
    from src.interventions import capture

    e, lm = ctx.e, ctx.model
    incremental = bool(e.inputs.get("frames"))
    frame_layers = {l for B in frames.values() for l in B}
    profile = set(e.reuse.layers) | (set() if incremental else frame_layers)
    capture_layers = tuple(sorted(profile | frame_layers))
    full_layers = [(l,) for l in sorted(profile)]
    full_layers.extend(dict.fromkeys(tuple(sorted(B)) for B in frames.values() if len(B) > 1))

    @lru_cache(maxsize=1)
    def endpoints(prompts, positions):
        return capture(lm, prompts, positions, layers=capture_layers)

    def arms(u):
        prompts, sites, donor = u.data["prompts"], u.data["sites"], 1 - u.data["direction"]
        positions = next(iter(sites.values()))  # R or all of C, which contains C_last
        h = endpoints(prompts, positions)[:, donor]
        out = [replace(NATIVE, name="source_time", role="reference", prompt=list(prompts[donor]))]
        for site, pos in sites.items():
            at = [positions.index(i) for i in pos]
            h_site = dict(zip(capture_layers, h[:, at]))

            def args(layers):
                layer = ",".join(map(str, layers))
                return f"{site}-L{layer}", {l: h_site[l] for l in layers}, dict(site=site, layer=layer, source="donor")

            for layers in full_layers:
                name, states, cols = args(layers)
                out.append(set_state(f"full@{name}", states, pos, **cols))
            for fid, B in frames.items():
                name, states, cols = args(sorted(B))
                suffix = f":{fid}" if incremental else ""
                a = interchange(f"frozen@{name}{suffix}", B, states, pos, frame=fid,
                                frame_width=sum(len(b) for b in B.values()), **cols)
                out.append(a)
                dose = "dose_by_layer" if len(B) > 1 else "dose"
                out.extend(matched(a, method, seed, name=f"{a.name}~{kind}-s{seed}")
                           for seed in e.reuse.control_seeds for kind, method in (("width", "width"), ("dose", dose)))
        return out

    # Each candidate is just its deciding token after the shared prefix, so no rollout is needed.
    return _study(e, lm, None, lambda: units, arms, lambda u, tokens, done: {}, max_new=0, batch=int(e.batch))


def load_adapter_reuse_frames(ctx, study, out):
    from src.interventions.hooks import device_of
    from src.utils.formats import sha256_file, write_json

    frames, provenance = {}, {}
    paths = study.inputs.get("frames") or {study.reuse.frame_id: [study.inputs.frame, study.inputs.frame_meta]}
    device = device_of(ctx.model)
    for fid, files in paths.items():
        path, meta = map(Path, files)
        if path.name != f"{fid}.pt" or meta != path.with_suffix(".json"):
            raise ValueError(f"expected sibling frame files for {fid}: {path}, {meta}")
        basis, reason = fr.load(path.parent, fid, frozen=True)
        if basis is None:
            raise ValueError(reason)
        frames[fid] = {l: b.to(device) for l, b in basis.items()}
        provenance[fid] = {"path": str(path), "sha256": sha256_file(path)}
    write_json(out / "frame-inputs.json", provenance)
    return frames


def run_adapter_reuse(cfg, out, ctx=None) -> None:
    from src.methods.lora import LoraRecipe, adapter_scan
    from src.studies.time_helpers import adapter_reuse_inputs

    e = cfg.study
    ctx = Context(cfg, out) if ctx is None else ctx
    frames = load_adapter_reuse_frames(ctx, e, out)
    info = {**run_info(cfg), "adapter": "acquisition"}
    with adapter_scan(ctx.model, LoraRecipe(), seed=20261023) as load:
        for block in e.reuse.blocks:
            path, pairs = adapter_reuse_inputs(e.reuse, block)
            units = adapter_reuse_units(ctx.model, pairs[:e.limit], block)
            load(path)  # PEFT keys and values are checked by the release restore path.
            run_study(ctx.model, adapter_reuse_study(ctx, units, frames), out, info)


def reuse_readouts(cfg, out):
    """Signed score margin, swing and share for each directed pair and intervention."""
    from src.utils.formats import write_jsonl

    path = Path(cfg.study.inputs.rows or out / "rows.jsonl")
    rows = table.read(path, "rows", COLUMNS)
    scores = table.read(path.with_name("scores.jsonl"), "scores")
    rows["margin"] = margin(rows, scores, "source", "base")
    readouts = []
    keys = ["model", "form", "adapter", "block", "unit"]
    for _, g in rows.groupby(keys, sort=False):
        margins = g.loc[g.role.isin(("native", "reference"))].set_index("arm")["margin"].to_dict()
        native = margins["native"]
        swing = margins["source_time"] - native
        for r in g.itertuples():
            if r.role in ("treatment", "control"):
                m = r.margin
                delta = m - native
                readouts.append({k: getattr(r, k) for k in (*keys, "subject", "time", "source_time", "labels", "site",
                                 "layer", "arm", "frame", "seed", "control_kind", "write_norm", "write_target", "match_error")}
                                | {"margin": m, "baseline_margin": native, "delta": delta, "native_s": swing,
                                   "fraction": delta / swing if abs(swing) > 0.1 else None})
    write_jsonl(out / "pair_readouts.jsonl", readouts)


# ---- episodes: the whole state from the asked time on swapped, in fictional office records ----

def episode_study(cfg: DictConfig, model) -> Study:
    """Fictional office-record pairs with block outputs from the query year on swapped every `layer_step` layers."""
    from src.core.answer.candidates import parse_answer
    from src.scenarios import episodes as ep
    from src.interventions.hooks import capture
    e, m = cfg.study, cfg.study.episodes
    us = [u for u in ep.units(model, seed=int(m.seed), n=int(m.units), dev_units=int(m.dev_units),
                              max_attempts=int(m.max_attempts)) if u["split"] == m.split][:e.get("limit") or None]
    layers = list(range(0, len(model.layers), int(m.layer_step)))

    def unit(u):
        p = ep.unit_prompts(model, u)
        R, ids = p["R_Tb"], list(u["predictions"].values())
        return Unit(id=u["unit_id"], subject=u["unit_id"], prompt=R["input_ids"],
                    candidates={c: model.continuation_ids(R["input_ids"], c) for c in dict.fromkeys(ids)},
                    labels=u["predictions"], columns={"scenario": "episode", "form": e.form, "split": u["split"],
                                                      "time": u["T_b"], "source_time": u["T_d"]},
                    data={"prompts": p, "names": [x["name"] for k in ("recipient", "donor") for x in u[k]["episodes"]]})

    def arms(u):
        R, D = u.data["prompts"]["R_Tb"], u.data["prompts"]["D_Td"]
        h = capture(model, [D["input_ids"]], D["SPAN"], layers=layers)[:, 0]
        return [set_state(f"full_state@{l}", {l: h[i]}, R["SPAN"], site="full_state", span="time_on", layer=str(l),
                          source="donor") for i, l in enumerate(layers)]

    def read(u, tokens, done):
        text = model.answer_text(tokens)
        return {"text": text, "done": done, "identity": parse_answer(text, u.data["names"], truncated=not done)["value"]}
    return _study(e, model, None, lambda: [unit(u) for u in us], arms, read, max_new=int(e.max_new), batch=int(e.batch))


# ---- compound request: a frame fitted on record-group trials (C domain) ----

class Compound:
    """Record groups, native answers and POST states for compound-request frame fits and evaluation."""

    def __init__(self, cfg: DictConfig, out: Path):
        from src.scenarios import record_groups as RG
        from src.interventions import Row, capture, run as engine
        from src.models import load_model
        e = self.e = cfg.study
        c = e.compound
        self.model, self.out, self.RG = load_model(cfg.model), out, RG
        self.layers = [int(l) for l in e.sites["in"]] if not isinstance(e.sites["in"], int) else [int(e.sites["in"])]
        self.groups = RG.compound_groups(self.model, seed=int(c.seed), n=int(c.groups), max_attempts=int(c.max_attempts))
        self.req = {(g["group_id"], t, cell): r for g in self.groups for (t, cell), r in g["requests"].items()}
        self.names = {g["group_id"]: [row["name"] for t in RG.COMPOUND_TABLES for row in g["tables"][t]["rows"]] for g in self.groups}
        by_len, self.native = defaultdict(list), {}
        for k, r in self.req.items():
            by_len[len(r["input_ids"])].append(k)
        for keys in by_len.values():
            for i in range(0, len(keys), int(e.batch)):
                part = keys[i:i + int(e.batch)]
                res = engine(self.model, [Row(prompt=list(self.req[k]["input_ids"]), score=False) for k in part],
                             max_new=int(e.max_new), stop_ids=self.model.stop_token_ids, batch=len(part))
                self.native.update({k: self.identify(k[0], r.tokens, r.done) for k, r in zip(part, res)})
        self.h = {k: capture(self.model, [list(r["input_ids"])], list(r["POST"]), layers=self.layers)[:, 0] for k, r in self.req.items()}
        order = {f: sorted([g for g in self.groups if g["fold"] == f], key=lambda g: seeded_key(c.seed, "dev", f, g["group_id"]))
                 for f in (0, 1)}
        self.dev = {g["group_id"] for f in order for g in order[f][:int(c.dev_groups)]}

    def identify(self, gid, tokens, done):
        from src.core.answer.candidates import partial_name_identity
        return partial_name_identity(self.model.answer_text(tokens), self.names[gid], truncated=not done)[0]

    def holder(self, g, cell):
        return self.RG.name_of(g["tables"]["R"], cell)

    def trials(self, g, kind):
        """Training or development (change/noop) trials of group g."""
        out = []
        for d, b, c in product(self.RG.COMPOUND_TABLES[1:], self.RG.CELLS, self.RG.CELLS):
            if kind == "change" and c != (1 - b[0], 1 - b[1]) or kind == "noop" and (c != b or d not in ("D1", "D2")):
                continue
            if not self.e.compound.clean or (self.native[(g["group_id"], "R", b)] == self.holder(g, b)
                                             and self.native[(g["group_id"], d, c)] == self.RG.name_of(g["tables"][d], c)):
                out.append({"id": f"{g['group_id']}|{b}|{d}|{c}", "group": g["group_id"], "base": (g["group_id"], "R", b),
                            "source": (g["group_id"], d, c), "labels": {"M0": self.holder(g, b), "CR": self.holder(g, c)}})
        return out

    def example(self, t):
        r = self.req[t["base"]]
        return {"prompt": list(r["input_ids"]), "cont": self.model.continuation_ids(r["input_ids"], t["labels"]["CR"]),
                "positions": list(r["POST"]), "sources": {l: self.h[t["source"]][i] for i, l in enumerate(self.layers)},
                "unit": t["group"]}


def compound_fit(cfg: DictConfig, out: Path) -> None:
    """One frame per training fold at the `in` site on the training trials, checked on its development trials."""
    x, e = Compound(cfg, out), cfg.study
    for f in (0, 1):
        fid = frame_id("CR", "in", f, int(e.fit.seed))
        if (out / "frames" / f"{fid}.json").exists():
            continue
        gs = [g for g in x.groups if g["fold"] == f]
        train = [t for g in gs if g["group_id"] not in x.dev for t in x.trials(g, "train")]
        dev = [g for g in gs if g["group_id"] in x.dev]
        change = [x.example(t) for g in dev for t in x.trials(g, "change")]
        fit_and_save(x.model, out, fid, x.layers, schedule(train, "CR", int(e.fit.updates), int(e.fit.batch), e.compound.seed, f"CR|f{f}"),
                     x.example, e.fit, change=change, every=change + [x.example(t) for g in dev for t in x.trials(g, "noop")],
                     label="CR", site="in", fold=f, seed=int(e.fit.seed), examples=len(train))


def compound_study(cfg: DictConfig, out: Path) -> tuple[Study, "Compound"]:
    """Evaluation trials of the first `limit` groups with the other fold's frame interchanged at POST."""
    x, e = Compound(cfg, out), cfg.study
    accounts = ("time_only", "relation_only", "compound", "no_op", "copy")

    def unit(g, b, d):
        c = (1 - b[0], 1 - b[1])
        base, src = (g["group_id"], "R", b), (g["group_id"], d, c)
        lab = {"time_only": x.holder(g, (b[0], c[1])), "relation_only": x.holder(g, (c[0], b[1])), "compound": x.holder(g, c),
               "no_op": x.native[base], "copy": x.native[src]}
        vals = [lab[a] for a in accounts]
        mask = None not in vals and len(set(vals)) == len(vals)
        r = x.req[base]
        return Unit(id=f"{g['group_id']}|{b[0]}{b[1]}|{d}", subject=g["group_id"], prompt=list(r["input_ids"]), labels=lab,
                    candidates={n: x.model.continuation_ids(r["input_ids"], n) for n in dict.fromkeys(lab[a] for a in accounts[:3])},
                    columns={"scenario": "record_group", "form": e.form, "fold": g["fold"], "strata": ["in_mask"] if mask else []},
                    data={"group": g, "base": base, "source": src})

    def arms(u):
        fid = frame_id("CR", "in", 1 - u.data["group"]["fold"], int(e.fit.seed))
        B, why = fr.load(out / "frames", fid)
        if B is None:
            return [Arm("CR@in", build=lambda rec, m=None: why)]
        return [interchange("CR@in", B, {l: x.h[u.data["source"]][x.layers.index(l)] for l in B}, list(x.req[u.data["base"]]["POST"]),
                            frame=fid, site="in", layer=",".join(map(str, sorted(B))), source="donor")]

    def read(u, tokens, done):
        return {"text": x.model.answer_text(tokens), "done": done, "identity": x.identify(u.subject, tokens, done)}
    units = [unit(g, b, d) for g in x.groups[:e.get("limit") or None] for b in x.RG.CELLS for d in ("D1", "D2")]
    return _study(e, x.model, None, lambda: units, arms, read, max_new=int(e.max_new), batch=int(e.batch)), x


def run(cfg: DictConfig, out: Path) -> None:
    """One rows table for every form, resumed by (unit, form)."""
    info = run_info(cfg)
    if cfg.study.name in ("surface_forms", "head_routes"):
        from src.studies.time_frame_forms import run as run_forms
        return run_forms(cfg, out)
    if cfg.study.get("scenario") == "episode":
        from src.models import load_model
        lm = load_model(cfg.model)
        return run_study(lm, episode_study(cfg, lm), out, info)
    if cfg.study.get("scenario") == "record_group":
        st, x = compound_study(cfg, out)
        return run_study(x.model, st, out, info)
    if cfg.study.name == "adapter_reuse":
        if cfg.model.name != "llama3_8b":
            raise ValueError("the saved acquisition adapters require Llama-3-8B-Instruct")
        return run_adapter_reuse(cfg, out)
    ctx = Context(cfg, out)
    if cfg.study.get("adapters"):
        return run_adapters(cfg, out, ctx, cfg.study.form)
    forms = list(cfg.study.get("run_forms") or [cfg.study.form])
    if cfg.study.get("host_transfer"):
        forms.append(cfg.study.host_transfer.form)
    for form in forms:
        run_study(ctx.model, study(ctx, form), out, info)
    if ctx.e.get("removal"):
        for panel, spec in ctx.e.removal.panels.items():
            run_study(ctx.model, tail_study(ctx, spec, panel), out, info)


def TRANSFORM(rows, scores, cfg):
    if rows["panel"].eq("time_transfer").any():
        rows = rows.copy()
        transfer = rows[rows["panel"].eq("time_transfer") & rows["arm"].eq(cfg.study.host_transfer.specificity_arm)
                        & rows["missing"].isna()]
        out = {}
        for _, g in transfer.groupby(["model", "history"]):
            for i, r in g.iterrows():
                target = r["labels"]["MT"]
                other = g[g["labels"].map(lambda lab: lab["MT"] != target)]
                if not other.empty:
                    out[i] = float(r["identity"] == target) - other["identity"].eq(target).mean()
        rows["time_specificity"] = rows.index.map(out)
        m = rows.loc[rows["time_specificity"].notna(), "support_margin"].astype(float)
        cut = m.groupby(rows["model"]).transform("median")
        rows.loc[m.dropna().index, "support_group"] = m.dropna().ge(cut.dropna()).map({True: "high", False: "low"})
    if "pair_group" in rows and rows["pair_group"].notna().any():
        rows = rows.assign(unit=rows["pair_group"].fillna(rows["unit"]))
    if cfg.study.get("adapters"):
        real = rows["scenario"].isna()
        native = rows[real & rows["arm"].isin(("native", "donor_native"))].copy()
        if not native.empty:
            keys = ["model", "form", "adapter", "block", "unit"]
            correct = {}
            for key, r in zip(native[keys].itertuples(index=False, name=None), native.itertuples()):
                target = r.labels.get("MT" if r.arm == "donor_native" else "M0", r.labels.get("gold"))
                correct.setdefault(key, {})[r.arm] = target is not None and r.missing is None and r.identity == target
            # Estimate-only inputs may carry archived eligibility without both native endpoint answers.
            paired = {key: all(ends.values()) for key, ends in correct.items() if len(ends) == 2}
            saved = rows.get("eligible", pd.Series(None, index=rows.index, dtype=object))
            rows = rows.assign(eligible=[paired.get(key, prior)
                                         for key, prior in zip(rows[keys].itertuples(index=False, name=None), saved)])
            measurements = rows.drop(index=native.index)
            # Native accuracy counts each state once, whether it appeared as a recipient, donor, or both.
            donor = native["arm"].eq("donor_native")
            native["unit"] = native["question"].where(~donor, native["source_unit"]).fillna(native["unit"])
            native.loc[donor, "labels"] = native.loc[donor, "labels"].map(lambda d: {**d, "gold": d["MT"]})
            rows = pd.concat([measurements, native.drop_duplicates(keys)], ignore_index=True)
    return rows, scores


def AFTER(est, cfg, out):
    e = cfg.study
    if not e.get("overlap"):
        return
    folder = Path(e.inputs.get("frames_run") or out) / "frames"
    records = []
    def record(name, value, by):
        if value is not None:
            records.append({**run_info(cfg), "estimand": name, "statistic": "fit_readout", "by": by,
                            "estimate": float(value)})

    for item in inventory(e):
        path = folder / f"{item['id']}.json"
        if path.is_file():
            meta = json.loads(path.read_text())
            for check in meta.get("checks", []):
                record("development_hit", check.get("hit_learned"), {"frame": item["id"], "update": check["update"]})
            record("training_hit_last_batch", meta.get("training_hit_last_batch"), {"frame": item["id"]})
    spec = e.overlap
    a, b = [fr.load(folder, frame_id(spec.label, spec.site, spec.fold, seed))[0] for seed in spec.seeds]
    if a is not None and b is not None:
        for l in a.keys() & b.keys():
            by = {"site": spec.site, "fold": spec.fold, "layer": l, "seeds": list(spec.seeds)}
            record("frame_overlap", (a[l].double() @ b[l].double().T).square().sum() / len(a[l]), by)
            record("frame_overlap_chance", len(b[l]) / a[l].shape[1], by)
    table.append(out / "estimates.jsonl", records, "estimates")


STAGES = {"fit": fit, "run": run, "readouts": reuse_readouts}
