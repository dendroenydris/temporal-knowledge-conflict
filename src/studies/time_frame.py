"""T4 time_frame: subspace frames of the asked time fitted on cross-subject question pairs and interchanged
(variants: templates, tail removal, adapters, episodes, compound record groups)."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from src.core.outcomes import hit, outcome
from src.core.stats import WHERE
from src.methods import das as fr
from src.methods.controls import matched
from src.methods.das import head_span
from src.studies.time_helpers import fit_and_save
from src.study import units as su
from src.study.arms import NATIVE, Arm, heads, interchange, set_state
from src.study.runner import Study, Unit, run_info, run_study
from src.utils.hashing import seeded_key, seeded_order

COLUMNS = {"strata": list, "site": str, "label": str, "schedule": str, "source_form": str, "variant": str, "panel": str,
           "eligible": bool, "pair_group": str}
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
    n = rows[(rows["arm"] == "native") & (rows["identity"] == rows["labels"].map(lambda d: (d or {}).get("M0")))]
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


# ---- units ----

def frame_pairs(K, cfg) -> list[dict]:
    """Cross-subject pairs of correctly answered states in the same fold, up to `quota[stratum]` per base."""
    t = K.table
    cor = defaultdict(dict)
    for r in t[(t["relation"] == "asked") & t["holder"].notna()].itertuples():
        cor[r.history][int(r.time)] = (r.holder, r.id)
    named = {h: {g for g, _ in v.values()} for h, v in cor.items()}
    ep, episode = defaultdict(set), {}
    for r in t[t["episode"].notna()].itertuples():
        ep[(r.history, int(r.episode))].add(r.holder)
        episode[(r.history, int(r.time))] = int(r.episode)
    subj, rel = dict(zip(t["history"], t["subject"])), dict(zip(t["history"], t["relation_pid"]))
    fold = su.subject_folds(set(subj.values()), cfg.key)
    donors = defaultdict(list)
    for h, v in cor.items():
        for y in v:
            donors[(rel[h], y, fold[subj[h]])].append(h)
    out = []
    for hb in sorted(cor):
        sb, f = subj[hb], fold[subj[hb]]
        for Tb, (M0, b) in sorted(cor[hb].items()):
            cand = []
            for Td in sorted({y for (r_, y, f_) in donors if r_ == rel[hb] and f_ == f} - {Tb}):
                MT = cor[hb].get(Td, (None,))[0]
                for hd in donors[(rel[hb], Td, f)]:
                    if subj[hd] == sb:
                        continue
                    MA, d = cor[hd][Td]
                    g = ep.get((hb, episode.get((hd, Td))), set())
                    MJ = next(iter(g)) if len(g) == 1 and None not in g and next(iter(g)) in named[hb] else None
                    if (MT is None and MJ is None) or MA in (M0, MT, MJ):
                        continue
                    lab = {k: v for k, v in zip(LABELS, (M0, MT, MJ, MA)) if v}
                    cand.append({"id": f"{b}<{d}", "b": b, "d": d, "recipient": sb, "fold": f, "Tb": Tb, "Td": Td,
                                 "labels": lab, "strata": strata(lab)})
            chosen = {}
            for st, q in dict(cfg.quota).items():
                for p in sorted((p for p in cand if st in p["strata"]), key=lambda p: seeded_key(cfg.key, st, p["id"]))[:q]:
                    chosen.setdefault(p["id"], p)
            out += chosen.values()
    return out


def per_recipient(pairs, key, tag, n, keep) -> list[dict]:
    """At most n pairs per recipient satisfying keep, in a seeded order."""
    count, out = defaultdict(int), []
    for p in sorted(pairs, key=lambda p: seeded_key(key, tag, p["id"])):
        if count[p["recipient"]] < n and keep(p):
            out.append(p)
            count[p["recipient"]] += 1
    return out


def schedule(pairs, label, n, batch, key, tag) -> list[list[dict]]:
    """n batches mixing 2/3 change pairs and 1/3 no-op pairs, cycling in seeded order."""
    pool = sorted((p for p in pairs if p["labels"].get(label)), key=lambda p: seeded_key(key, tag, p["id"]))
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
        self.K = su.known(list(e.inputs.materials), e.inputs.labels)
        sites = OmegaConf.to_container(e.sites) if e.get("sites") else su.frames_config(e.inputs.frames_run)["sites"]
        self.sites = {k: (list(v) if not isinstance(v, int) else [int(v)]) for k, v in sites.items()}
        self.q, self.forms, self._frames = {}, OmegaConf.to_container(e.forms), {}
        self.frames_dir = Path(e.inputs.get("frames_run") or out) / "frames"
        q0 = self.questions(e.form)
        self.pairs = [p for p in frame_pairs(self.K, e.pairs) if q0.aligned(p["b"], p["d"])]

    def questions(self, form) -> su.Questions:
        if form not in self.q:
            f = self.forms[form]
            self.q[form] = su.Questions(self.model, list(self.e.inputs.materials), template=f.get("template", "P1"),
                                        instruction=f.get("instruction"), read=f.get("read", "after_time"),
                                        year=f.get("year", "digits"), name_caches=list(self.e.name_caches))
        return self.q[form]

    def states(self, form, sids) -> su.States:
        st = su.States(self.out / "states" / form)
        need = [s for s in dict.fromkeys(sids) if not st.has(s)]
        if need:
            st = su.States.capture(self.model, self.questions(form), sorted(set(need) | set(st.idx["rows"])),
                                   sorted({l for v in self.sites.values() for l in v}), self.out / "states" / form,
                                   batch=int(self.e.batch))
        return st

    def frame(self, fid):
        """A frame fitted in this run (frames inside head write spaces) or in the frames run."""
        if fid not in self._frames:
            own = fr.load(self.out / "frames", fid)
            self._frames[fid] = own if own[0] is not None else fr.load(self.frames_dir, fid)
        return self._frames[fid]

    def head_sets(self) -> dict:
        """{name: [(layer, head)]} of the chosen heads and their layer-matched random draws."""
        if not self.e.inputs.get("heads"):
            return {}
        c = json.loads(Path(self.e.inputs.heads).read_text())["chosen"]
        return {self.e.heads.name: [tuple(h) for h in c["heads"]],
                **{f"random_set/{j}": [tuple(h) for h in d] for j, d in enumerate(c["draws"][:int(self.e.heads.draws)])}}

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
                        "shared": labels if sch else [lab], "restrict": r,
                        "id": frame_id(lab, site, f, seed, sch) + (f"-{r.replace('/', '')}" if r else "")})
    return out


# ---- fit ----

def fit(cfg: DictConfig, out: Path) -> None:
    if cfg.study.get("scenario") == "record_group":
        return compound_fit(cfg, out)
    fit_frames(Context(cfg, out))


def fit_frames(ctx: Context) -> None:
    out = ctx.out
    e, q = ctx.e, ctx.questions(ctx.e.form)
    dev_n, lim = int(e.fit.dev_subjects), e.fit.get("dev_limit")
    dev = {f: set(seeded_order({p["recipient"] for p in ctx.pairs if p["fold"] == f}, e.pairs.key, "dev")[:dev_n])
           for f in (0, 1)}       # per fold the subjects whose pairs check the fits and never train them
    states = ctx.states(e.form, [s for p in ctx.pairs for s in (p["b"], p["d"])])
    for item in inventory(e):
        fid, layers, label = item["id"], ctx.sites[item["site"]], item["label"]
        if (ctx.frames_dir / f"{fid}.json").exists() or (out / "frames" / f"{fid}.json").exists():
            continue
        pool = [p for p in ctx.pairs if p["fold"] == item["fold"] and all(p["labels"].get(x) for x in item["shared"])]
        train = [p for p in pool if p["recipient"] not in dev[item["fold"]]]
        held = [p for p in pool if p["recipient"] in dev[item["fold"]]]
        example = lambda p, label=label, layers=layers: {
            "prompt": q.ids(p["b"]), "cont": q.conts(p["b"], [p["labels"][label]])[0], "positions": q.R(p["b"]),
            "sources": {l: states.get(l, p["d"]) for l in layers}, "unit": p["recipient"]}
        tag = f"{'|'.join(item['shared'])}|{item['site']}|f{item['fold']}|s{item['seed']}"
        spans = {l: ctx.span(item["restrict"]).to(ctx.model.device) for l in layers} if item["restrict"] else None
        fit_and_save(ctx.model, out, fid, layers, schedule(train, label, int(e.fit.updates), int(e.fit.batch), e.pairs.key, tag),
                     example, e.fit, change=[example(p) for p in held if p["labels"][label] != p["labels"]["M0"]][:lim],
                     every=[example(p) for p in held[:lim]], spans=spans, examples=len(train),
                        **{k: item[k] for k in ("label", "site", "fold", "seed", "schedule", "shared", "restrict")})


# ---- run ----

def pair_arms(ctx, form, states, u) -> list:
    """Interchange arms of the other fold's frames, their controls, and full_state at the main site."""
    p, e, sf = u.data["pair"], ctx.e, u.data.get("source_form")
    pos, out = ctx.questions(form).R(p["b"]), []
    src = ctx.states(sf, [p["d"]]) if sf else states
    for item in inventory(e):
        if item["fold"] == p["fold"] or (sf and item["label"] != "MT"):
            continue
        B, why = ctx.frame(item["id"])
        if B is None:
            continue
        r = item["restrict"]
        name = f"{item['label']}@{item['site']}" + (f"-{item['schedule']}" if item["schedule"] else "") + (f":{e.heads.name}" if r else "")
        a = interchange(name, B, {l: src.get(l, p["d"]) for l in B}, pos, frame=item["id"], label=item["label"],
                        site=item["site"], schedule=item["schedule"], layer=",".join(map(str, sorted(B))),
                        source="donor", source_unit=p["d"], source_form=sf, heads=r)
        if r and r.startswith("random_set/"):
            a = replace(a, name=f"{name}~{r}", role="control", control_of=name, control_kind="random_set", seed=int(r.split("/")[1]))
        out.append(a)
        for kind, seeds in e.controls.items():
            out += [matched(a, kind, s, name=f"{name}~{kind}" + (f"/{s}" if kind == "width" else "")) for s in seeds]
    if e.get("full_state") and not sf:
        l = ctx.sites[e.full_state][0]
        out.append(set_state(f"full_state@{e.full_state}", {l: states.get(l, p["d"])}, pos, site=e.full_state,
                             layer=str(l), source="donor", source_unit=p["d"]))
    return out


def study(ctx: Context, form: str) -> Study:
    e, q = ctx.e, ctx.questions(form)
    pairs = [p for p in ctx.pairs if q.aligned(p["b"], p["d"])]
    if e.get("eval"):           # one pair of the stratum per recipient (seeded)
        pairs = per_recipient(pairs, e.pairs.key, "eval", int(e.eval.per_recipient), lambda p: e.eval.stratum in p["strata"])
    if e.get("limit"):
        keep = sorted({p["recipient"] for p in pairs})[:int(e.limit)]
        pairs = [p for p in pairs if p["recipient"] in keep]
    states = ctx.states(form, [s for p in pairs for s in (p["b"], p["d"])])
    extra = {sf: per_recipient(pairs, e.pairs.key, sf, int(e.source_forms[sf].per_recipient),   # year-change pairs
                               lambda p, sf=sf: "MT-change" in p["strata"] and q.aligned(p["b"], p["d"], ctx.questions(sf)))
             for sf in (e.get("source_forms") or {})}
    for sf, ps in extra.items():
        ctx.states(sf, [p["d"] for p in ps])

    def unit(p, sf=None):
        u = _unit(q, p, id=p["id"] + (f"|{sf}" if sf else ""), history=p["b"].rsplit(":", 1)[0], fold=p["fold"], time=p["Tb"],
                  source_time=p["Td"], source_unit=p["d"], form=form, strata=p["strata"], source_form=sf)
        u.data["source_form"] = sf
        return u
    return _study(e, ctx.model, q, lambda: [unit(p) for p in pairs] + [unit(p, sf) for sf, ps in extra.items() for p in ps],
                  lambda u: pair_arms(ctx, form, states, u))


# ---- removal: the asked time removed at the chat tail ----

def tail_study(ctx: Context, form: str) -> Study:
    """Native-correct questions with M_T frame coordinates and head outputs mean-ablated at the chat tail."""
    e, q, t = ctx.e, ctx.questions(form), ctx.K.table
    fold = su.subject_folds(set(t["subject"]), e.pairs.key)
    ok = list(t[(t["relation"] == "asked") & t["holder"].notna()].itertuples())
    ref, by = None, defaultdict(list)
    for r in sorted(ok, key=lambda r: seeded_key(e.pairs.key, "removal", r.id)):
        tail = [q.ids(r.id)[i] for i in q.tail(r.id)]
        ref = ref or tail
        if tail == ref:
            by[r.subject].append(r)
    rows = [x for s_ in sorted(by)[:e.get("limit") or None] for x in by[s_][:int(e.removal.per_subject)]]
    support = {f: [r.id for r in ok if fold[r.subject] == f and r.subject in by][:e.removal.get("mean_rows")] for f in (0, 1)}
    n, layers = len(ref), sorted({l for site in e.removal.sites for l in ctx.sites[site]})
    states = ctx.states(form, [s_ for v in support.values() for s_ in v])
    mean = {f: {l: torch.stack([states.get(l, s_)[-n:] for s_ in v]).mean(0) for l in layers} for f, v in support.items() if v}
    sets, zmean = ctx.head_sets(), {}
    if sets:
        from src.interventions import record_heads
        hs = sorted({h for v in sets.values() for h in v})
        for f, v in support.items():
            Z = [record_heads(ctx.model, q.ids(s_), list(q.pos(s_).year), q.tail(s_))["Z"] for s_ in v]
            zmean[f] = {(l, h): torch.stack([z[l][h] for z in Z]).mean(0) for l, h in hs}

    def arms(u):
        g, out = 1 - u.columns["fold"], []
        pos = q.tail(u.id)
        for site in e.removal.sites:
            fid = frame_id("MT", site, g, e.fit.seed)
            B, why = ctx.frame(fid)
            if B is None or g not in mean:
                continue
            a = interchange(f"ablate:MT@{site}", B, {l: mean[g][l] for l in B}, pos, frame=fid, label="MT", site=site,
                            span="tail", source="mean", layer=",".join(map(str, sorted(B))))
            out += [a, matched(a, "width", 104, name=f"{a.name}~width/104"), matched(a, "dose", 104)]
        for name, hs in sets.items():
            a = heads(f"heads:{e.heads.name}", {"z": [(l, h, pos, zmean[g][(l, h)]) for l, h in hs], "year": list(q.pos(u.id).year)},
                      heads=name, span="tail")
            out.append(a if name == e.heads.name else replace(a, name=f"{a.name}~{name}", role="control", control_of=a.name,
                                                               control_kind="random_set", seed=int(name.split("/")[1])))
        return out

    def unit(r):
        return Unit(id=r.id, subject=r.subject, prompt=q.ids(r.id), candidates=dict(zip([r.holder], q.conts(r.id, [r.holder]))),
                    labels={"M0": r.holder}, columns={"history": r.history, "fold": fold[r.subject], "time": int(r.time),
                                                      "form": form, "span": "tail"})
    return _study(e, ctx.model, q, lambda: [unit(r) for r in rows], arms)


# ---- adapters: the base model's time interface read under learned-fact adapters ----

def same_subject_pairs(ctx, form, per_base) -> list[dict]:
    """Aligned same-history pairs with different holders, up to `per_base` per base in seeded order."""
    q, t = ctx.questions(form), ctx.K.table
    out = []
    for h, g in t[(t["relation"] == "asked") & t["holder"].notna()].groupby("history", sort=True):
        rs = list(g.itertuples())
        for b in rs:
            cand = [{"id": f"{b.id}<{d.id}", "b": b.id, "d": d.id, "recipient": b.subject, "Tb": int(b.time),
                     "Td": int(d.time), "labels": {"M0": b.holder, "gold": b.holder, "MT": d.holder}}
                    for d in rs if d.holder != b.holder and q.aligned(b.id, d.id)]
            out += sorted(cand, key=lambda p: seeded_key(ctx.e.pairs.key, "adapters", p["id"]))[:per_base]
    return out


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
                    candidates=dict(zip([p["labels"]["MT"]], q.conts(p["d"], [p["labels"]["MT"]]))))] + \
            [set_state(f"full@{site}", {l: h[layers.index(l)]}, q.R(p["b"]), site=site, layer=str(l), source="donor",
                       source_unit=p["d"]) for site, l in sites.items()]
    return _study(e, ctx.model, q, lambda: [_unit(q, p, form=form, adapter=adapter, block=block, time=p["Tb"],
                                                  source_time=p["Td"], source_unit=p["d"]) for p in pairs], arms)


def run_adapters(cfg, out, ctx, form) -> None:
    """Run the base model (no block), then each saved adapter of each block."""
    from src.methods.lora import LoraRecipe, adapter_scan
    a, info = cfg.study.adapters, run_info(cfg)
    pairs = same_subject_pairs(ctx, form, int(a.per_base))[:cfg.study.get("limit") or None]
    run_study(ctx.model, adapter_study(ctx, form, pairs, "base", None), out, info)
    root = Path(cfg.study.inputs.adapters)
    with adapter_scan(ctx.model, LoraRecipe(**a.recipe), seed=int(a.lora_init)) as load:
        for b in a.blocks:
            for name in a.names:
                ad = root / "adapters" / f"block{b}" / name / "adapter.pt"
                load(ad if ad.exists() else root / f"block{b}" / name / "adapter.pt")
                run_study(ctx.model, adapter_study(ctx, form, pairs, name, int(b)), out, info)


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
    ctx = Context(cfg, out)
    if cfg.study.get("adapters"):
        return run_adapters(cfg, out, ctx, cfg.study.form)
    for form in cfg.study.get("run_forms") or [cfg.study.form]:
        run_study(ctx.model, study(ctx, form), out, info)
        if cfg.study.get("removal"):
            run_study(ctx.model, tail_study(ctx, form), out, info)


def TRANSFORM(rows, scores, cfg):
    if "pair_group" in rows and rows["pair_group"].notna().any():
        rows = rows.assign(unit=rows["pair_group"].fillna(rows["unit"]))
    if cfg.study.get("adapters") and not cfg.study.inputs.get("rows"):
        nat = {(r["unit"], r["adapter"], r["block"], r["arm"]): r["identity"]
               for r in rows[rows["arm"].isin(("native", "donor_native"))].to_dict("records")}
        rows = rows.assign(eligible=[nat.get((r["unit"], r["adapter"], r["block"], "native")) == r["labels"].get("M0")
                                     and nat.get((r["unit"], r["adapter"], r["block"], "donor_native")) == r["labels"].get("MT")
                                     for r in rows.to_dict("records")])
    return rows, scores


STAGES = {"fit": fit, "run": run}
