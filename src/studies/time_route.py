"""time_route: where the asked time is read and carried."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from itertools import combinations, product
from os.path import commonprefix
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.core import table
from src.core.answer.resolve import Resolver, load_names, name_surfaces
from src.core.known import Known, saved_answer
from src.core.outcomes import candidate_scores, first_divergent_margin, margin, outcome
from src.core.predicates import known_at, unique_holder, wrong_period
from src.core.stats import estimate
from src.data.history import read_support
from src.data.templama import POSITION_HOLDER, matched_reference_ids
from src.interventions import capture, record_heads
from src.interventions.edges import EdgeBlock, PositionSet
from src.interventions.heads import attention_layers, layer_matched_draws
from src.methods.controls import gaussian_like, matched
from src.studies import route_direction
from src.studies.time_helpers import year_mean
from src.study import plans
from src.study.arms import Arm, add, compose, cut, heads, set_state
from src.scenarios.fictional import same_outside
from src.study.runner import Study, Unit, estimate_tables, run_info, run_study
from src.study.units import DATED_FORMS as FORM_NAMES, DATED_TEMPLATES as FORMS
from src.study.units import Questions, final_dated_answers, final_correct, instruction_text
from src.study.screen import Screen, Selection, best_window, quota_screen, requalified, screen_confirm, top_k
from src.utils.formats import json_bytes, read_json, sha256_bytes, sha256_file
from src.utils.hashing import seeded_int, seeded_key

COLUMNS = {"cell": str, "code": str, "direction": int, "slot": int, "direct": str, "pre": str, "edit": str,
           "screened_heads": int, "alias_tokens": dict, "year_gap": int, "pid": str}

# route cells by the reading direction b of a unit: (time tokens, between span, subject) from b or from d
CELLS = {"S_only": "bbd", "S_removed": "ddb", "direct_only": "dbb", "direct_removed": "bdd", "mid_only": "bdb",
         "mid_removed": "dbd"}
CODES = {"native": (0, 0, 0), "time": (1, 1, 1), **{k: tuple(int(c == "d") for c in v) for k, v in CELLS.items()}}
TERMS = {"direct": (0,), "mid": (1,), "subject": (2,), "direct_x_mid_x_subject": (0, 1, 2)}


def _per_unit(rows: pd.DataFrame, values: dict) -> pd.Series:
    """values {unit: v} placed on the first row of each unit (NaN elsewhere)."""
    first = ~rows["unit"].duplicated()
    return pd.Series([values.get(u, np.nan) if f else np.nan for u, f in zip(rows["unit"], first)], index=rows.index,
                     dtype=float)


@outcome
def route_factorial(rows, scores, term, a="source", b="base", kind="full"):
    """Main effect or interaction of the 2^3 route cube on the margin s(a) - s(b)."""
    m = margin(rows, scores, a, b, kind)
    out = {}
    for u, g in rows.assign(_m=m).groupby("unit", sort=False):
        y = {CODES[x]: v for x, v in zip(g["arm"], g["_m"]) if x in CODES and np.isfinite(v)}
        if len(y) == 8:
            out[u] = sum(np.prod([2 * c[i] - 1 for i in TERMS[term]]) * v for c, v in y.items()) / 4
    return _per_unit(rows, out)


@outcome
def slot_margin(rows, scores, a, b, kind="full"):
    """s(a) - s(b) where a role may name the row's donor slot ("donor_source:{slot}")."""
    def score(role):
        name = lambda s: role.format(slot=int(s)) if s is not None and s == s else role
        r = rows.assign(labels=[{**(d or {}), "_r": (d or {}).get(name(s))} for d, s in zip(rows["labels"], rows["slot"])])
        return candidate_scores(r, scores, "_r", kind)
    return score(a) - score(b)


# ---- composition of the direct route and the pre-route (held-out models over subject folds) ----

FOLDS, CONFLICT, AGREE = 5, (("1", "3"), ("3", "1")), (("1", "1"), ("3", "3"))
W_GRID, G_GRID = np.linspace(0, 1, 101), np.linspace(-10, 10, 401)


def _centred(v):
    v = np.asarray(v, float)
    return v - v.mean()


def composition_cells(rows, scores, kind):
    """{unit: (labels, times, {(direct, pre): centred log-probs}, {grid year: ...}, subject)}."""
    by = table.score_bank(scores, kind)
    out = {}
    for u, g in rows.groupby("unit", sort=False):
        lab = g["labels"].iloc[0]
        hs = [lab["h1"], lab["h2"], lab["h3"]]
        vec = lambda r: None if any(h not in by.get(r, {}) for h in hs) else _centred([by[r][h] for h in hs])
        cells, grid, t = {}, {}, {}
        for _, r in g[g["control_of"].isna()].iterrows():
            if r["direct"] == "grid":
                grid[int(r["time"])] = vec(r["row"])
            else:
                cells[(r["direct"], r["pre"])] = vec(r["row"])
                if r["direct"] == r["pre"]:
                    t[r["direct"]] = int(r["time"])
        out[u] = (lab, t, cells, grid, g["subject"].iloc[0])
    return out


def _interp(t, c, grid, y):
    pts = {t["1"]: c[("1", "1")], t["3"]: c[("3", "3")], **{k: v for k, v in grid.items() if v is not None}}
    ys = sorted(pts)
    return np.array([np.interp(y, ys, [pts[k][i] for k in ys]) for i in range(len(pts[ys[0]]))])


def _predict(model, unit, i, j, p):
    lab, t, c, grid, _ = unit
    if model == "M_dir":
        return c[(i, i)]
    if model == "M_pre":
        return c[(j, j)]
    if model == "M_mix":
        return p * c[(i, i)] + (1 - p) * c[(j, j)]
    if model == "M_cal":
        return _interp(t, c, grid, p * t[i] + (1 - p) * t[j])
    add = c[(i, "0")] + c[("0", j)] - c[("0", "0")]
    if model == "M_add":
        return add
    g = {"1": lab["h1"], "3": lab["h3"]}
    return add + p * (np.array([float(k == g[i] == g[j]) for k in (lab["h1"], lab["h2"], lab["h3"])]) - 1 / 3)


def _loss(model, units, targets, p=None):
    out = {}
    for u, unit in units.items():
        errs = []
        for i, j in targets:
            try:
                y, x = _predict(model, unit, i, j, p), unit[2].get((i, j))
            except (TypeError, KeyError):
                continue
            if y is not None and x is not None:
                errs.append(float(((y - x) ** 2).mean()))
        if errs:
            out[u] = float(np.mean(errs))
    return out


def held_out(model, units, targets):
    """{unit: held-out loss}; the mixing weight or interaction fitted by grid search on the other subject folds."""
    fold = {u: int(seeded_key("hc|fold", x[4]), 16) % FOLDS for u, x in units.items()}
    out = {}
    for k in range(FOLDS):
        train = {u: x for u, x in units.items() if fold[u] != k}
        test = {u: x for u, x in units.items() if fold[u] == k}
        if not test:
            continue
        p = None
        if model in ("M_mix", "M_cal", "M_int"):
            grid = W_GRID if model != "M_int" else G_GRID
            losses = {}
            for weight in grid:
                errors = _loss(model, train, targets, weight)
                if errors and np.isfinite(mean := np.mean(list(errors.values()))):
                    losses[weight] = mean
            if not losses:
                continue
            p = min(losses, key=losses.get)
        out.update(_loss(model, test, targets, p))
    return out


@outcome
def composition_gain(rows, scores, model, versus, kind="full"):
    """Per unit: held-out loss difference between two composition models on conflict (or agreeing for M_int) cells."""
    units = composition_cells(rows, scores, kind)
    targets = AGREE if model == "M_int" else CONFLICT
    a, b = held_out(model, units, targets), held_out(versus, units, targets)
    return _per_unit(rows, {u: a[u] - b[u] for u in a if u in b})


# ---- run side: questions, the model's known states, the reader ----



class Route:
    """Questions, answer labels, positions, states and answer reader for real-fact route studies."""

    def __init__(self, cfg: DictConfig):
        from src.models import load_model
        e = self.e = cfg.study
        self.lm = load_model(cfg.model)
        self.n = len(self.lm.layers)
        roster = e.inputs.get("pair_roster")
        self.roster = read_json(roster) if roster else None
        completion, sampled = e.get("few_shot_completion"), e.get("sample_demonstrations", False)
        if completion and self.roster is None:
            raise ValueError("few-shot completion needs a fixed pair roster")
        years = {p["history"]: p["times"] for p in self.roster} if completion else None
        self.qs = Questions(self.lm, list(e.inputs.materials), template="P0" if completion or sampled else FORMS.values(),
                            read_span="to_prompt_end", completion_years=years, sample_demonstrations=sampled,
                            same_relation_demonstrations=e.get("same_relation_demonstrations", ()),
                            completion_seed=e.seed_key if sampled else int(e.seed) if completion else 0,
                            collision=False, dictionary=read_json(e.inputs.dictionary),
                            key=lambda r: f"{r['template_id']}:{r['history_id']}:{r['year']}",
                            name_caches=list(e.inputs.get("name_caches") or ()))
        self.q = self.qs.rows
        self.answers = plans.answer_labels(e.inputs.labels) if e.inputs.get("labels") else {}
        self.native_states = None
        if not e.inputs.get("labels") and e.known and e.inputs.get("known"):
            native = table.read(Path(e.inputs.known), "rows")
            if native.empty:
                raise ValueError(f"no planning rows in {e.inputs.known}")
            self.native_states = Known.from_rows(native).table
        final = e.inputs.get("final_answers") or e.inputs.get("known")
        self.final = final_dated_answers(final, cfg.model.name) if final and (e.get("year_gap") or e.get("access_restrictions")) else None
        self._states, self._resolver = {}, None

    def known(self, form: str) -> Known:
        """States of one form with a single applicable holder."""
        recs = []
        for k, r in self.q.items():
            if r["template_id"] != FORMS[form]:
                continue
            a, x = r["applicability"], saved_answer(self.answers.get(r["prompt_id"]) or {})
            only = len(a["applicable_ids"]) == 1 and not set(a["uncertain_ids"]) - set(a["applicable_ids"])
            recs.append({"id": k, "subject": r["subject_id"], "history": r["history_id"], "time": int(r["year"]),
                         "form": form, "holder": a["applicable_ids"][0] if only else None, "pid": r["property_pid"],
                         "answer": x["identity"], "relation": x["relation"]})
        frame = pd.DataFrame(recs)
        if self.native_states is not None:
            columns = ["history", "time", "form"]
            states = self.native_states[self.native_states["form"] == form].drop_duplicates(columns)
            frame = frame.drop(columns=["answer", "relation"]).merge(
                states.drop(columns=["id", "subject"]), on=columns, how="left", suffixes=("", "_native"))
            frame.loc[frame["holder"] != frame.pop("holder_native"), ["answer", "relation"]] = None
        return Known(frame)

    def pos(self, k):
        return self.qs.pos(k)

    def states(self, k):
        """(embeddings [T, d], block outputs [n, T, d]) of a question, in the model's dtype."""
        if k not in self._states:
            ids = list(self.pos(k).input_ids)
            dt = next(self.lm.hf_model.parameters()).dtype
            out = capture(self.lm, [ids], list(range(len(ids))), causal=self.lm.supports_edge_blocks,
                          include_input=True)[:, 0].to(dt)
            if len(self._states) > 16:
                self._states.clear()
            self._states[k] = (out[0], out[1:])
        return self._states[k]

    def spans(self, k) -> dict:
        p = self.pos(k)
        Y, S, T = list(p.year), list(p.subject), len(p.input_ids)
        if p.form == "P0":
            return {"time": Y, "between": list(p.between), "subject": S, "read": list(range(max(S) + 1, T)),
                    "post_time": list(range(max(Y) + 1, T))}
        read = list(range(max(Y) + 1, T))
        return {"subject": S, "time": Y, "read": read, "nonfinal": read[:-1], "final": [T - 1]}

    def aligned(self, a, b, outside=("time",)) -> bool:
        """Equal spans and identical ids outside `outside`; year-first also checks non-empty between and unmerged '?'."""
        pa, pb = self.pos(a), self.pos(b)
        sa, sb = self.spans(a), self.spans(b)
        if sa != sb or not same_outside(pa.input_ids, pb.input_ids, {i for n in outside for i in sa[n]}):
            return False
        if "between" in sa:
            merged = lambda p: "?" in self.lm.tokenizer.decode([p.input_ids[max(p.subject)]])
            return bool(sa["between"]) and not merged(pa) and not merged(pb)
        return True

    def reader(self, keys):
        """read(unit, tokens, done) resolved over the holders of `keys`'s histories."""
        qids = set().union(*(self.qs.holders(k) for k in keys))
        if self._resolver is None or not qids <= self._resolver[0]:
            self._resolver = qids, Resolver(load_names(sorted(qids), list(self.e.inputs.name_caches)))
        resolver = self._resolver[1]
        return lambda u, tokens, done: self.qs.read(u.data["question"], tokens, done, resolver=resolver)

    def engine(self, max_new=None):
        return {"max_new": self.e.max_new if max_new is None else max_new, "batch": self.e.batch,
                "stop_text": self.qs.stop_text,
                "first_divergent": bool(self.e.get("first_divergent"))}


def key(form, h, t):
    return f"{FORMS[form]}:{h}:{t}"


def natives_screen(ctx: Route, wanted: dict, quota_units=None) -> Screen:
    """Native answers of every question a plan needs ({key: planned holder}); requalified: the answer names it."""
    def unit(k, g):
        q = ctx.q[k]
        return Unit(k, q["subject_id"], list(ctx.pos(k).input_ids), labels={"gold": g}, data={"question": k},
                    columns={"history": q["history_id"], "form": q.get("route_form") or FORM_NAMES[q["template_id"]],
                             "time": int(q["year"])})
    units = lambda _: Study("natives", lambda: [unit(k, g) for k, g in wanted.items()], lambda u: [],
                            ctx.reader(list(wanted)), COLUMNS, ctx.engine())
    def select(rows, scores, est):
        if ctx.e.get("year_gap") is not None or ctx.e.get("access_restrictions"):
            rows = rows[rows["done"].eq(True)]
        return requalified(rows, scores, est)
    if quota_units is not None:
        quotas = dict(ctx.e.relation_quotas)
        path = ctx.e.inputs.get("reference_ids")
        refs, params = None, quotas
        if path is not None or ctx.e.get("matched_shares"):
            ids = (read_json(path) if path is not None
                   else matched_reference_ids(ctx.q.values(), position_holders=POSITION_HOLDER in quotas))
            if not isinstance(ids, list) or not ids or not all(isinstance(k, str) for k in ids):
                raise ValueError("reference_ids must be a nonempty JSON list of reference IDs")
            refs = set(ids)
            if unknown := refs - {p["pair"] for p in quota_units}:
                raise ValueError(f"reference_ids contains unknown candidates: {sorted(unknown)[:5]}")
            params = {"quotas": quotas, "reference_ids_sha256": sha256_file(path) if path is not None else sha256_bytes(json_bytes(ids))}
        scan = lambda out: quota_screen(ctx.qs, quota_units, quotas, lambda p: aligned_contrast(ctx, p), out,
                                        seed=ctx.e.seed_key, max_new=int(ctx.e.max_new), batch=int(ctx.e.get("native_batch", ctx.e.batch)),
                                        reference_ids=refs)
        return Screen("natives", units, select, "relation_quotas", params=params, scan=scan)
    return Screen("natives", units, select, "requalified",
                  params={"complete": True} if ctx.e.get("year_gap") is not None or ctx.e.get("access_restrictions") else {})


def candidates(sel: Selection, keys: dict) -> tuple[dict, dict] | None:
    """(labels, candidates) of the requalified natives of `keys` {role: question}, or None if any is missing."""
    labels, conts = {}, {}
    for role, k in keys.items():
        x = sel.chosen.get(k)
        if x is None:
            return None
        q = x["identity"] or f"answer:{k}"
        labels[role] = q
        conts.setdefault(q, x["tokens"] or [0])
    return labels, conts


# ---- arms ----

def write(ctx: Route, name, k, span, frm, layers="all", **columns) -> Arm:
    """Set a span of question k to the states of question `frm` (its embeddings at layer "input")."""
    P = ctx.spans(k)[span]
    emb, out = ctx.states(frm)
    ls = range(ctx.n) if layers == "all" else layers
    src = {"input": emb[P]} if layers == "input" else {l: out[l][P] for l in ls}
    return set_state(name, src, P, span=span, layer=layers if isinstance(layers, str) else ",".join(map(str, ls)), **columns)


def twin(ctx: Route, arm: Arm, own: str, seed) -> Arm:
    """Norm twin of a block-output write: base state plus seeded Gaussian with matching per-position norm."""
    _, out = ctx.states(own)
    P, src = arm.params["positions"], arm.params["sources"]
    rnd = {l: out[l][P].float() + gaussian_like(s.float() - out[l][P].float(), seeded_int(seed, l, digits=12)).to(s.device)
           for l, s in src.items()}
    return replace(set_state(arm.name, {l: v.to(src[l].dtype) for l, v in rnd.items()}, P), columns=arm.columns)


def control(arm: Arm, kind: str, seed: int) -> Arm:
    return replace(arm, name=f"{arm.name}~{kind}", role="control", control_of=arm.name, control_kind=kind, seed=seed,
                   columns={**arm.columns, "seed": seed})


def on(ctx: Route, arm: Arm, k) -> Arm:
    """The arm run on question k's prompt."""
    return replace(arm, prompt=list(ctx.pos(k).input_ids))


def cube_cell(ctx: Route, uid, keys, code, spans=("between", "subject")) -> list[Arm]:
    """One route-cube cell and its norm twin (`code` picks question 0/1 for time, between, subject)."""
    t, k = code[0], keys[int(code[0])]
    cols = {"op": "route_cell", "code": code, "source": "time"}
    sets = [write(ctx, code, k, s, keys[int(code[i + 1])]) for i, s in enumerate(spans) if set(code[1:i + 2]) != {t}]
    if not sets:
        return [on(ctx, Arm(code, "route_cell", build=lambda rec, m=None: ([], ()), columns=cols), k)]
    arm = replace(compose(code, *sets) if len(sets) > 1 else sets[0], name=code, columns={**cols, "layer": "all"})
    rnd = [twin(ctx, a, k, (ctx.e.seed_key, uid, code, a.columns["span"])) for a in sets]
    tw = control(replace(compose(code, *rnd) if len(rnd) > 1 else rnd[0], columns=arm.columns), "norm", 104)
    return [on(ctx, arm, k), on(ctx, tw, k)]


CELL_OF = {v: k for k, v in CELLS.items()} | {"bbb": "native", "ddd": "time"}
MEAN = {"bb": "mean_base", "bd": "mean_S", "db": "mean_mid", "dd": "mean_both"}
STRATA = {"main": ("main", "main"), "wrong_period": ("repair", "transfer")}


def directions(rows: pd.DataFrame, scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expand pair runs into both reading directions (0 then 1), mapping cube/mean codes to directional arms."""
    if "code" not in rows or rows["code"].isna().all():
        return rows, scores
    out, sc, by = [], [], scores.groupby("row")
    for _, r in rows.iterrows():
        code = r["code"] if isinstance(r["code"], str) else "000" if r["arm"] == "native" else None
        dirs = [int(r["direction"])] if r.get("direction") is not None and r["direction"] == r["direction"] else (0, 1)
        lab = r["labels"]
        for i in dirs:
            x = r.to_dict()
            if code:
                rel = "".join("b" if c == str(i) else "d" for c in code if c in "01")
                name = MEAN[rel] if code[0] == "y" else CELL_OF[rel]
                x["arm"] = f"{name}~{r['control_kind']}" if r["control_of"] else name
                x["control_of"] = name if r["control_of"] else None
                x["cell"] = name if name in CELLS else None
            else:
                x["arm"], x["control_of"] = (re.sub(r"/\d", "", v) if isinstance(v, str) else v for v in (r["arm"], r["control_of"]))
            t = (r["time"], r["source_time"])
            x.update(unit=f"{r['unit']}:{i}", stratum=STRATA[r["stratum"]][i], time=t[i], source_time=t[1 - i],
                     relation=r["relation"] if i == 0 else None,
                     labels={"base": lab[f"h{i}"], "source": lab[f"h{1 - i}"],
                             **({"partner": lab["partner"]} if "partner" in lab else {})}, row=len(out))
            if x["arm"].startswith("access_") and isinstance(r.get("alias_tokens"), dict):
                x["labels"]["source"] = next(q for q in r["alias_tokens"] if q != lab[f"h{i}"])

            if r["row"] in by.groups:
                sc.append(by.get_group(r["row"]).assign(row=len(out)))
            out.append(x)
    return pd.DataFrame(out), (pd.concat(sc, ignore_index=True) if sc else scores.iloc[:0])


def read_directions(path, scores=None):
    """Load route tables and expand their paired directions before estimating."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if scores is not None and not Path(scores).is_file():
        raise FileNotFoundError(scores)
    return directions(table.read(path, "rows", COLUMNS),
                      table.read(Path(scores) if scores is not None else path.with_name("scores.jsonl"), "scores"))


# ---- cube: units, arms, studies ----

def time_pairs(ctx: Route, form="year_first", limit=None) -> list[dict]:
    """Per subject one aligned pair of times with different single applicable holders, in hashed order."""
    gap = ctx.e.get("year_gap")
    if gap is not None and (not isinstance(gap, int) or gap < 1):
        raise ValueError("year_gap must be a positive integer")
    s = ctx.known(form).states(where=[unique_holder, known_at] if ctx.e.known else [unique_holder])
    if gap is not None or ctx.e.get("access_restrictions"):
        # The final-resolver roster supersedes older development planning labels.
        archive = (getattr(ctx, "final", None) or {}).get(FORMS[form])
        if archive is None:
            s = s[s["holder"].eq(s["answer"]) & s["relation"].eq("asked")]
        else:
            use = [a for a in archive.values() if final_correct(a)
                   and key(form, a["history_id"], a["year"]) in ctx.q]
            s = pd.DataFrame([{"subject": a["subject_id"], "history": a["history_id"], "time": a["year"],
                               "holder": a["valid_ids"][0]} for a in use],
                             columns=["subject", "history", "time", "holder"])
    out = []
    grouping = "history" if gap is not None else "subject"
    for group, g in s.groupby(grouping, sort=True):
        subj = g["subject"].iloc[0]
        hold = g.set_index(["history", "time"])["holder"]
        cand = [(h, a, b) for h, x in g.groupby("history") for a, b in combinations(sorted(x["time"]), 2)
                if (gap is None or b - a == gap) and hold[h, a] != hold[h, b]]
        for h, a, b in sorted(cand, key=lambda c: seeded_key(ctx.e.seed_key, subj, *c)):
            ka, kb = key(form, h, a), key(form, h, b)
            if ctx.aligned(ka, kb):
                prim = int(seeded_key(ctx.e.seed_key, h, a, b), 16) % 2
                out.append({"pair": f"main:{group}", "subject": subj, "history": h, "times": [a, b], "primary": prim,
                            "keys": [ka, kb], "holders": [hold[h, a], hold[h, b]], "stratum": "main"})
                break
        if grouping == "subject" and limit and len(out) >= limit:
            break
    return plans.first_subjects(out, limit, subject=lambda u: u["subject"])


def wrong_period_pairs(ctx: Route, form="year_first", limit=None) -> list[dict]:
    """Wrong-period answers paired with the nearest time where their applicable holder is answered correctly."""
    s = ctx.known(form).states(where=[unique_holder])
    ok = s[known_at(s)]
    out = []
    for _, w in s[wrong_period(s)].iterrows():
        o = ok[(ok["history"] == w["history"]) & (ok["holder"] == w["holder"])]
        if o.empty or not w["answer"]:
            continue
        t = int(min(o["time"], key=lambda y: (abs(y - w["time"]), y)))
        kw, kt = key(form, w["history"], w["time"]), key(form, w["history"], t)
        if ctx.aligned(kw, kt):
            out.append({"pair": f"wp:{w['history']}:{w['time']}", "subject": w["subject"], "history": w["history"],
                        "times": [int(w["time"]), t], "keys": [kw, kt], "holders": [w["answer"], w["holder"]],
                        "stratum": "wrong_period"})
        if limit and len(out) >= limit:
            break
    return out


def partner(ctx: Route, u, b) -> tuple | None:
    """(question, holder) of another subject's same-relation, same-time question differing only at the subject."""
    k = u["keys"][b]
    s = ctx.known("year_first").states(where=[unique_holder, known_at])
    s = s[(s["time"] == u["times"][b]) & (s["subject"] != u["subject"]) & (s["pid"] == ctx.q[k]["property_pid"])]
    for c in sorted(s["id"], key=lambda x: seeded_key(ctx.e.seed_key, "partner", u["subject"], x)):
        if ctx.aligned(k, c, outside=("subject",)) and ctx.pos(k).input_ids != ctx.pos(c).input_ids:
            return c, s.set_index("id").at[c, "holder"]
    return None


def reference_pairs(ctx):
    """One fixed, seeded different-holder contrast per singleton reference, with a shared prompt prefix."""
    states = ctx.known("year_first").states(where=[unique_holder])
    units = []
    for h, group in states[states["pid"].isin(ctx.e.relation_quotas)].groupby("history", sort=False):
        rows = list(group.itertuples(index=False))
        for r in rows:
            alternatives = [t for t in rows if t.holder != r.holder]
            if not alternatives:
                continue
            t = min(alternatives, key=lambda t: seeded_key(ctx.e.seed_key, "contrast", r.id, t.id))
            p = dict(pair=r.id, subject=r.subject, history=h, pid=r.pid, stratum="main", primary=0,
                     times=[r.time, t.time], keys=[r.id, f"{r.id}~{t.id}"], holders=[r.holder, t.holder])
            if ctx.e.get("access_competitor") == "first_other_in_schedule":
                p["competitor"] = alternatives[0].holder
            units.append(p)
    return units


def aligned_contrast(ctx, pair):
    ref, contrast = pair["keys"]
    return ctx.aligned(ref, contrast) and len({ctx.qs.continuation(ref, ctx.qs.canon[q])[0]
                                                for q in pair["holders"]}) == 2


def cube_plan(ctx: Route) -> list[dict]:
    if ctx.e.get("relation_quotas"):
        return plans.require(reference_pairs(ctx), "changing singleton reference")
    if getattr(ctx, "roster", None) is not None:
        if ctx.e.wrong_period or ctx.e.year_last or ctx.e.positive_controls:
            raise ValueError("a fixed pair roster is for the main year-first pairs only")
        units = []
        for p in ctx.roster:
            h, times, ks = p["history"], p["times"], p["keys"]
            if (p["stratum"] != "main" or ks != [key("year_first", h, t) for t in times]
                    or len(times) != 2 or len(set(p["holders"])) != 2
                    or (ctx.e.year_gap is not None and times[1] - times[0] != ctx.e.year_gap)
                    or any(ctx.q[k]["subject_id"] != p["subject"] or ctx.q[k]["applicability"]["applicable_ids"] != [g]
                           for k, g in zip(ks, p["holders"], strict=True))):
                raise ValueError(f"invalid fixed pair {p['pair']}")
            if ctx.aligned(*ks):
                units.append(p)
        return plans.require(units, "aligned roster pair")
    units = time_pairs(ctx, limit=ctx.e.limit)
    if ctx.e.wrong_period:
        units += wrong_period_pairs(ctx, limit=ctx.e.limit)
    for u in units:
        if u["stratum"] == "main" and ctx.e.positive_controls:
            u["partner"] = partner(ctx, u, u["primary"])
        if u["stratum"] == "main" and ctx.e.year_last:
            k1 = [key("year_last", u["history"], t) for t in u["times"]]
            u["year_last"] = k1 if all(k in ctx.q for k in k1) and ctx.aligned(*k1) else None
    return plans.require(units, "route unit")


def wanted(units) -> dict:
    """{question: planned holder} of every question a plan's units read (pair, partner, year-last pair, donors)."""
    out = {}
    for u in units:
        out.update(zip(u["keys"], u["holders"]))
        if u.get("partner"):
            out[u["partner"][0]] = u["partner"][1]
        out.update(zip(u.get("year_last") or [], u["holders"]))
        for dn in u.get("donors", ()):
            out.update(zip(dn["keys"], dn["holders"]))
    return out


def pair_unit(ctx, u, sel, form="year_first", keys=None, b=None) -> Unit | None:
    """The unit of a pair of questions (labels h0, h1, partner) or, with b, of one direction (base, source)."""
    keys = keys or u["keys"]
    roles = {"h0": keys[0], "h1": keys[1]} if b is None else {"base": keys[b], "source": keys[1 - b]}
    if form == "year_first" and u.get("partner") and b is None:
        roles["partner"] = u["partner"][0]
    got = candidates(sel, roles) or candidates(sel, {r: roles[r] for r in list(roles)[:2]})
    if got is None:
        return None
    i = b or 0
    uid = u["pair"] + (":P1" if form == "year_last" else "") + ("" if b is None else f":{b}")
    return Unit(uid, u["subject"], list(ctx.pos(keys[i]).input_ids), got[1], got[0],
                {"history": u["history"], "form": form, "stratum": u["stratum"], "time": u["times"][i],
                 "source_time": u["times"][1 - i], "year_gap": abs(u["times"][1] - u["times"][0]), "pid": u.get("pid")},
                {"keys": keys, "plan": u, "question": keys[i], "source": keys[1 - i]})


ACCESS = ("full", "both", "subject", "final", "none")


def year_access(pos, layers):
    """Keep the original causal edges except the specified later queries to the year."""
    keys = tuple(pos.year)
    subject = set(pos.subject)
    final = {pos.final}
    later = set(range(max(keys) + 1, len(pos.input_ids)))
    for kind, allowed in zip(ACCESS, (later, subject | final, subject, final, set())):
        blocked = tuple(sorted(later - allowed))
        yield kind, (() if not blocked else (EdgeBlock(PositionSet(blocked), PositionSet(keys), 0, layers),))


def access_candidates(ctx, u, surfaces):
    """Score the paired holder or the configured schedule competitor on access arms."""
    bank, eligible = {}, True
    competitor = u.data["plan"].get("competitor")
    for i, k in enumerate(u.data["keys"]):
        if i not in ctx.e.get("directions", (0, 1)):
            continue
        contrast = competitor if competitor and i == u.data["plan"]["primary"] else u.labels[f"h{1 - i}"]
        labels = (u.labels[f"h{i}"], contrast)
        tokens, canon = {}, []
        for q in labels:
            entry = ctx.qs.dictionary["identities"][q] if competitor else surfaces[q]
            canonical = ctx.qs.continuation(k, entry["canonical"])[0]
            canon.append(canonical)
            tokens[q] = sorted({canonical, *(ctx.qs.continuation(k, a)[0] for a in entry["aliases"])})
        eligible &= len(set(canon)) == len(canon)
        bank[k] = tokens
    if not eligible and not competitor:
        return False
    u.data["access_aliases"] = bank
    if competitor or len(bank) != 2:
        return True
    u.columns["alias_tokens"] = bank[u.data["keys"][0]]
    u.candidates.update({f"token:{i}": [i] for xs in u.columns["alias_tokens"].values() for i in xs})
    return True


def with_aliases(u, arm, k):
    aliases = u.data["access_aliases"][k]
    candidates = {**{q: x for q, x in u.candidates.items() if not q.startswith("token:")},
                  **{f"token:{t}": [t] for xs in aliases.values() for t in xs}}
    return replace(arm, candidates=candidates, columns={**arm.columns, "alias_tokens": aliases})


def access_arms(ctx, u):
    for i, k in enumerate(u.data["keys"]):
        if k not in u.data["access_aliases"]:
            continue
        for name, edges in year_access(ctx.pos(k), ctx.n):
            a = cut(f"access_{name}/{i}", edges, direction=i)
            yield with_aliases(u, on(ctx, a, k), k)


def cube_arms(ctx: Route, u: Unit) -> list[Arm]:
    """Cube (or time-mean) cells with norm twins, primary-direction positive controls, or year-last subject swaps."""
    keys, p = u.data["keys"], u.data["plan"]
    out = cube_cell(ctx, u.id, keys, "111")
    if u.columns["form"] == "year_last":
        return out + [on(ctx, write(ctx, f"subject_swap/{i}", keys[i], "subject", keys[1 - i], op="set_state",
                                    source="time", direction=i), keys[i]) for i in (0, 1)]
    if ctx.e.source == "time_mean":
        return out + mean_arms(ctx, u)
    out += [a for c in product("01", repeat=3) if "".join(c) not in ("000", "111")
            for a in cube_cell(ctx, u.id, keys, "".join(c))]
    if "partner" in u.labels:
        i, k = p["primary"], p["partner"][0]
        b, d = keys[i], keys[1 - i]
        out += [on(ctx, a, b) for a in (
            write(ctx, "pc_time", b, "time", d, [1], op="set_state", source="time", direction=i),
            write(ctx, "pc_subject", b, "subject", k, op="set_state", source="partner", direction=i),
            write(ctx, "pc_subject_l1", b, "subject", k, [1], op="set_state", source="partner", direction=i))]
    if "access_aliases" in u.data:
        if "alias_tokens" in u.columns:
            out = [with_aliases(u, a, keys[int(a.columns["code"][0])]) if a.columns.get("code") else a for a in out]
        out.extend(access_arms(ctx, u))
    return out


def mean_arms(ctx: Route, u: Unit) -> list[Arm]:
    """Time tokens set to mean of the history's other aligned times; between/subject set to either question."""
    keys, p = u.data["keys"], u.data["plan"]
    b = keys[0]
    others = [k for k in ctx.q if k.startswith(f"{FORMS['year_first']}:{p['history']}:") and k not in keys
              and ctx.aligned(b, k)]
    if not others:
        return []
    Y = ctx.spans(b)["time"]
    emb, out = year_mean(ctx.lm, list(ctx.pos(b).input_ids), Y, [[ctx.pos(k).input_ids[i] for i in Y] for k in others])
    dt = ctx.states(b)[1].dtype
    ybar = [set_state("ybar", {"input": emb.to(dt)}, Y), set_state("ybar", {l: out[l].to(dt) for l in range(ctx.n)}, Y)]
    arms = []
    for m, s in product((0, 1), repeat=2):
        code = f"y{m}{s}"
        sets = [write(ctx, code, b, "between", keys[m]), write(ctx, code, b, "subject", keys[s])]
        cols = {"op": "route_cell", "source": "time_mean", "code": code}
        arms.append(replace(compose(code, *ybar, *sets), columns=cols))
        if m != s:
            rnd = twin(ctx, sets[1], keys[m], (ctx.e.seed_key, u.id, code))
            arms.append(control(replace(compose(code, *ybar, sets[0], rnd), columns={**cols, "direction": m}), "norm", 104))
    return arms


def cube_study(ctx: Route, units) -> Study:
    def confirm(sel):
        if ctx.e.get("relation_quotas"):
            plan = {u["pair"]: u for u in units}
            active = [plan[k] for k in sel["natives"].chosen if k in plan]
        else:
            active = units
        us = [pair_unit(ctx, u, sel["natives"]) for u in active]
        if ctx.e.get("access_restrictions"):
            ctx.lm.require_edge_blocks()
            if ctx.e.source != "time":
                raise ValueError("access restrictions require the date-swap cube")
            panel = [u for u in us if u is not None and u.columns["stratum"] == "main"]
            holders = {q for u in panel for q in list(u.labels.values())[:2]}
            canon = {q: ctx.qs.canon[q] for q in holders}
            surfaces = name_surfaces(holders, list(ctx.e.inputs.name_caches),
                                     fallback={q: {"canonical": x, "aliases": []} for q, x in canon.items()}, labels=canon)
            for u in panel:
                access_candidates(ctx, u, surfaces)
        if ctx.e.source == "time":
            us += [pair_unit(ctx, u, sel["natives"], "year_last", u["year_last"]) for u in active if u.get("year_last")]
        us = [x for x in us if x is not None]
        return Study(ctx.e.name, lambda: us, lambda x: cube_arms(ctx, x), ctx.reader(wanted(active)),
                     COLUMNS, ctx.engine(ctx.e.get("confirm_max_new")))
    return confirm


# ---- displacement: another subject's change of time at the subject ----

def donors(ctx: Route, u, b, n) -> list[dict]:
    """Other subjects' same-relation aligned histories at (tb, td), up to n['change'] and n['constant']."""
    s = ctx.known(ctx.e.form).states(where=[unique_holder, known_at]).set_index(["history", "time"])
    kb, (tb, td) = u["keys"][b], (u["times"][b], u["times"][1 - b])
    got = {"change": [], "constant": []}
    for h in sorted({h for h, t in s.index if t == tb}, key=lambda x: seeded_key(ctx.e.seed_key, "donor", u["subject"], x)):
        if (h, td) not in s.index or s.at[(h, tb), "subject"] == u["subject"] or s.at[(h, tb), "pid"] != ctx.q[kb]["property_pid"]:
            continue
        ms, ma = s.at[(h, tb), "holder"], s.at[(h, td), "holder"]
        st = "change" if ms != ma else "constant"
        db, dd = key(ctx.e.form, h, tb), key(ctx.e.form, h, td)
        if {ms, ma} & set(u["holders"]) or len(got[st]) >= n[st] or not ctx.aligned(kb, db, outside=("subject",)) \
                or not ctx.aligned(db, dd):
            continue
        got[st].append({"subject": s.at[(h, tb), "subject"], "keys": [db, dd], "holders": [ms, ma], "stratum": st})
    return got["change"] + got["constant"]


def displacement_plan(ctx: Route) -> list[dict]:
    units = []
    for u in time_pairs(ctx, ctx.e.form):
        ds = donors(ctx, u, u["primary"], ctx.e.donors)
        if ds:
            units.append({**u, "pair": f"c1:{u['subject']}", "donors": ds})
        if ctx.e.limit and len(units) >= ctx.e.limit:
            break
    return plans.require(units, "recipient")


def displacement_study(ctx: Route, units):
    def unit(u, sel):
        b = u["primary"]
        roles = {"base": u["keys"][b], "source": u["keys"][1 - b]}
        for k, dn in enumerate(u["donors"]):
            roles.update({f"donor_base:{k}": dn["keys"][0], f"donor_source:{k}": dn["keys"][1]})
        roles = {r: q for r, q in roles.items() if q in sel.chosen or r in ("base", "source")}
        got = candidates(sel, roles)
        return got and Unit(u["pair"], u["subject"], list(ctx.pos(roles["base"]).input_ids), got[1], got[0],
                            {"history": u["history"], "form": ctx.e.form, "time": u["times"][b], "source_time": u["times"][1 - b]},
                            {"question": roles["base"], "source": roles["source"], "plan": u})

    def arms(x):
        kb, kd, span = x.data["question"], x.data["source"], ctx.e.span
        ls = range(ctx.n) if ctx.e.layers == "all" else list(ctx.e.layers)
        same = write(ctx, "same", kb, span, kd, ctx.e.layers, op="set_state", source="time")
        out = [same, control(twin(ctx, same, kb, (ctx.e.seed_key, x.id, "same")), "norm", 104)]
        P, own = ctx.spans(kb)[span], ctx.states(kb)[1]
        for k, dn in enumerate(x.data["plan"]["donors"]):
            if f"donor_source:{k}" not in x.labels:
                continue
            (_, a), (_, c) = ctx.states(dn["keys"][0]), ctx.states(dn["keys"][1])
            cols = {"source": "displacement", "stratum": dn["stratum"], "slot": k, "source_unit": dn["subject"],
                    "span": span, "layer": ctx.e.layers if isinstance(ctx.e.layers, str) else ",".join(map(str, ls))}
            v = {l: (c[l][P].float() - a[l][P].float()) for l in ls}
            if ctx.e.op == "add":
                arm = add(f"donor:{k}", v, P, **cols)
                out += [arm, matched(arm, "norm", 104)]
            else:
                arm = set_state(f"donor:{k}", {l: (own[l][P].float() + v[l]).to(own.dtype) for l in ls}, P, **cols)
                out += [arm, control(twin(ctx, arm, kb, (ctx.e.seed_key, x.id, k)), "norm", 104)]
            out.append(Arm(f"native:{k}", role="reference", build=lambda rec, m=None: ([], ()),
                           columns={k2: cols[k2] for k2 in ("stratum", "slot", "source_unit")}))
        return out

    def confirm(sel):
        us = [x for x in (unit(u, sel["natives"]) for u in units) if x]
        return Study(ctx.e.name, lambda: us, arms, ctx.reader(wanted(units)), COLUMNS, ctx.engine())
    return confirm


# ---- composition of the direct route and the pre-route ----

def composition_plan(ctx: Route) -> list[dict]:
    """Per subject one triple with native-correct endpoints and an eligible distinct midpoint holder."""
    form = "year_first"
    s = ctx.known(form).table
    support = read_support(ctx.e.inputs.support)
    model = ctx.e.model_key
    units = []
    for subj, g in s.groupby("subject", sort=True):
        cand = []
        for h, x in g.groupby("history"):
            if h not in support:
                continue
            ys = {}
            for y in x["time"]:
                app = support[h].applicability(y, ctx.e.tier)
                if len(app["applicable_ids"]) == 1 and not app["uncertain_ids"]:
                    ys[y] = app["applicable_ids"][0]
            ok = [r.time for r in x.itertuples() if r.time in ys and r.answer == ys[r.time]]
            spec = []
            for t1, t3 in combinations(sorted(ok), 2):
                m = (t1 + t3) // 2
                if m not in ys or len({ys[t1], ys[t3], ys[m]}) < 3:
                    continue
                lo = hi = m
                while ys.get(lo - 1) == ys[m]:
                    lo -= 1
                while ys.get(hi + 1) == ys[m]:
                    hi += 1
                spec.append((abs(2*m - lo - hi), seeded_key("hc", model, h, t1, t3), t1, t3, m))
            if spec:
                _, _, t1, t3, m = min(spec)
                cand.append((seeded_key("hc", model, subj, h), h, t1, t3, m, ys))
        if not cand:
            continue
        _, h, t1, t3, m, ys = min(cand)
        k1, k3 = key(form, h, t1), key(form, h, t3)
        if not ctx.aligned(k1, k3):
            continue
        holders = [ys[t1], ys[t3], ys[m]]
        grid = sorted((y for y in ys if t1 < y < t3 and y != m and ys[y] in holders),
                      key=lambda y: seeded_key("hc|grid", model, h, y))
        grid = [y for y in sorted([m, *grid[:ctx.e.n_grid - 1]]) if ctx.aligned(k1, key(form, h, y))]
        if m not in grid:
            continue
        units.append({"pair": f"hc|{h}", "subject": subj, "history": h, "times": [t1, t3], "m": m, "grid": grid,
                      "keys": [k1, k3], "holders": holders, "stratum": "main"})
    units.sort(key=lambda u: seeded_key("hc|order", model, u["subject"]))
    return plans.require(units[:ctx.e.limit], "composition unit")


def composition_study(ctx: Route, units):
    def arms(x):
        k1, k3 = x.data["plan"]["keys"][:2]
        p, t1, t3 = ctx.pos(k1), *x.data["plan"]["times"]
        cut_ = lambda name, q: cut(name, (p.route_cut(q, 0, ctx.n),))
        to3 = lambda: write(ctx, "time", k1, "time", k3, "input")
        pre = lambda name, src: [write(ctx, name, k1, "between", src), write(ctx, name, k1, "subject", src)]
        own = {k1: k1, k3: k3}
        cells = {"time": ([to3()], "3", "3", t3), "cut_after_time": ([cut_("cut", "after_year")], "0", "0", t1),
                 "cut_pre@1": ([cut_("cut", "between_and_subject")], "1", "0", t1),
                 "cut_pre@3": ([to3(), cut_("cut", "between_and_subject")], "3", "0", t3),
                 "cut_direct@1": ([cut_("cut", "after_subject")], "0", "1", t1),
                 "cut_direct@3": ([to3(), cut_("cut", "after_subject")], "0", "3", t3),
                 "clamp_pre@1": (pre("clamp", k3), "1", "3", t1), "clamp_pre@3": ([to3(), *pre("clamp", k1)], "3", "1", t3)}
        out = []
        for name, (parts, d, q, t) in cells.items():
            cols = {"op": "composition", "direct": d, "pre": q, "time": t}
            out.append(replace(compose(name, *parts) if len(parts) > 1 else parts[0], name=name, columns=cols))
            if name.startswith("clamp"):
                base = k1 if name.endswith("@1") else k3
                rnd = [twin(ctx, a, own[base], (ctx.e.seed_key, x.id, name, a.columns["span"])) for a in parts if a.op == "set_state" and a.columns.get("layer") == "all"]
                out.append(control(replace(compose(name, *[a for a in parts if a.columns.get("layer") == "input"], *rnd), columns=cols), "norm", 104))
        for y in x.data["plan"]["grid"]:
            a = write(ctx, f"grid@{y}", k1, "time", key("year_first", x.data["plan"]["history"], y), "input")
            out.append(replace(a, columns={"op": "composition", "direct": "grid", "pre": "grid", "time": y}))
        return out

    def confirm(sel):
        us = []
        for u in units:
            got = candidates(sel["natives"], dict(zip(("h1", "h3"), u["keys"])))
            if got:
                labels, conts = got
                k1, h2 = u["keys"][0], u["holders"][2]
                labels["h2"], conts[h2] = h2, ctx.qs.conts(k1, [h2])[0]
                us.append(Unit(u["pair"], u["subject"], list(ctx.pos(k1).input_ids), conts, labels,
                               {"history": u["history"], "form": "year_first", "direct": "1", "pre": "1", "time": u["times"][0]},
                               {"question": u["keys"][0], "plan": u}))
        return Study(ctx.e.name, lambda: us, arms, ctx.reader(wanted(units)), COLUMNS, ctx.engine())
    return confirm


# ---- site scan: where along the layers a change of the asked time is read ----

def site_curves(rows, scores, span) -> pd.DataFrame:
    """Per subject (rows) and layer (columns): the span's swap minus its norm twin on the margin s(source) - s(base)."""
    arms = sorted(set(rows.loc[(rows["span"] == span) & (rows["role"] == "treatment"), "arm"]))
    e = {"name": "c", "statistic": "difference", "value": {"margin": ["source", "base"]}, "by": ["layer"],
         "arm": {"arm": arms}, "against": "control:norm"}
    _, units = estimate(rows, scores, [e], B=1, seed=0)
    d = pd.DataFrame([{"layer": int(u["by"]["layer"]), "unit": u["unit"], "value": u["value"]} for u in units])
    return d.pivot(index="unit", columns="layer", values="value")


def layer_rule(cy: np.ndarray, cn: np.ndarray, rule) -> dict:
    """Calibrated in/star/late layers and band points from time (cy) and nonfinal-read (cn) curves."""
    n = len(cy)
    ins, stars = np.flatnonzero(cy >= rule["in_fraction"] * cy[0]), [l for l in range(n) if np.all(cy[l:] < rule["star_below"])]
    starts, ends = np.flatnonzero(cn >= rule["band_start"]), np.flatnonzero(cy >= rule["band_end"])
    if not len(ins) or not stars or not len(starts) or not len(ends) or starts[0] > ends[-1]:
        return {}
    band = sorted(set(np.rint(np.linspace(starts[0], ends[-1], rule["band_points"])).astype(int).tolist()))
    return {"layers": {"in": int(ins[-1]), "star": int(stars[0]), "late": n - rule["late_from_end"]}, "band": band} \
        if len(band) > 1 else {}


def scan_arms(ctx: Route, x: Unit) -> list[Arm]:
    """Per question and span, single-layer swaps to the other question's states (with copy/norm controls)."""
    keys, out = x.data["keys"], cube_cell(ctx, x.id, x.data["keys"], "111")
    for i, k in enumerate(keys):
        for span in ctx.e.spans:
            if not ctx.spans(k)[span]:
                continue
            layers = ctx.e.get("layers_by_span", {}).get(span)
            for l in layers or ctx.e.layers or range(ctx.n):
                a = write(ctx, f"{span}@{l}/{i}", k, span, keys[1 - i], [l], op="set_state", source="time", direction=i)
                out.append(on(ctx, a, k))
                if ctx.e.get("copy"):
                    copy = write(ctx, f"{a.name}~copy", k, span, k, [l], source="same_time", direction=i)
                    out.append(on(ctx, replace(copy, role="control", control_of=a.name, control_kind="copy"), k))
                if ctx.e.twins:
                    out.append(on(ctx, control(twin(ctx, a, k, (ctx.e.seed_key, x.id, span, l, i)), "norm", 104), k))
    return out


def site_screen(ctx: Route, units, forms=None) -> Screen:
    def study(sel):
        if forms is None:
            us = [x for u in units if (x := pair_unit(ctx, u, sel["natives"], ctx.e.form))]
        else:
            us = [x for plans_ in forms for u in plans_
                  if all(k in sel["natives"].chosen for k in u["matched_keys"])
                  and (x := pair_unit(ctx, u, sel["natives"], u["form"]))]
        return Study("scan", lambda: us, lambda x: scan_arms(ctx, x),
                     ctx.reader(k for x in us for k in x.data["keys"]), COLUMNS, ctx.engine(0))

    rules = list(ctx.e.site_rules)
    params = {"rules": rules}
    if "best_window" in rules:
        params["width"] = int(np.floor(12 * ctx.n / 32 + 0.5))
    if "layer_rule" in rules:
        params["layer_rule"] = dict(ctx.e.layer_rule)

    def select(rows, scores, est):
        if rows.empty:
            return {}, False
        rows, scores = directions(rows, scores)
        chosen = {}
        if "best_window" in rules:
            band, _ = best_window(site_curves(rows, scores, "nonfinal"), params["width"])
            chosen["band"] = band
        if "layer_rule" in rules:
            cy, cn = (site_curves(rows, scores, s).mean(0).reindex(range(ctx.n)).to_numpy(float) for s in ("time", "nonfinal"))
            chosen.update(layer_rule(cy, cn, params["layer_rule"]))
        return chosen, not rules or bool(chosen.get("band"))
    return Screen("sites", study, select, "+".join(rules), params=params)


def template_scan(ctx: Route, units, out, run):
    """The same pairs through all requested templates, requalified jointly."""
    definitions = OmegaConf.load(ctx.e.forms_config).forms
    by_form, needed = [], {}
    for u in units:
        matched, family = [], []
        for form in ctx.e.template_forms:
            spec = definitions[form]
            keys = [key(FORM_NAMES[spec.schedule], u["history"], t) for t in u["times"]]
            if any(k not in ctx.q for k in keys):
                break
            if spec.get("instruction"):
                for k in keys:
                    r = ctx.q[k]
                    ctx.q[f"{form}:{k}"] = {**r, "text": instruction_text(r["text"], spec.instruction), "route_form": form}
                keys = [f"{form}:{k}" for k in keys]
            if not ctx.aligned(*keys):
                break
            matched.extend(keys)
            family.append({**u, "keys": keys, "pair": f"{u['pair']}:{form}", "form": form, "matched_keys": matched})
        else:
            by_form.append(family)
            needed.update(wanted(family))
            if ctx.e.limit and len(by_form) >= ctx.e.limit:
                break
    plans.require(needed, "matched template pairs")
    screens = [natives_screen(ctx, needed), site_screen(ctx, units, by_form)]
    return screen_confirm(ctx.lm, screens, lambda _: None, out, run, B=ctx.e.B, seed=ctx.e.seed)


# ---- site scans under learned adapters ----

@outcome
def crossing_layer(rows, scores, early, late):
    """Per block: linearly interpolated layer where late span's share of the native swing reaches early span's."""
    d = rows.assign(m=first_divergent_margin(rows, scores, "source", "base"))
    ref = {a: d[d["arm"] == a].set_index("unit")["m"] for a in ("native", "time")}
    w = d[d["op"] == "set_state"]
    w = w.assign(delta=w["m"] - w["unit"].map(ref["native"]), s=w["unit"].map(ref["time"]) - w["unit"].map(ref["native"]))
    out = {}
    for blk, g in w.groupby("block"):
        r = g.groupby(["span", "layer"])[["delta", "s"]].sum()
        share = r["delta"] / r["s"]
        layers = sorted({int(x) for x in g["layer"]})
        gap = [share[(early, str(l))] - share[(late, str(l))] for l in layers]
        k = next((i for i, x in enumerate(gap) if x <= 0), None)
        if k is not None:
            out[blk] = float(layers[0] if k == 0 else layers[k - 1] + (layers[k] - layers[k - 1]) * gap[k - 1] / (gap[k - 1] - gap[k]))
    first = ~rows["block"].duplicated()
    return pd.Series([out.get(b, np.nan) if f else np.nan for b, f in zip(rows["block"], first)], index=rows.index, dtype=float)


class Learned(Route):
    """Site scans on a learning run's block worlds under each block's adapter."""

    def __init__(self, cfg: DictConfig):
        from src.models import load_model
        from src.study.learning import training_config
        self.e, self.lm = cfg.study, load_model(cfg.model)
        self.n, self.run = len(self.lm.layers), Path(self.e.inputs.learning)
        self.L = training_config(self.run)
        self.q, self._states = {}, {}

    def pos(self, k):
        return self.q[k]

    def spans(self, k) -> dict:
        p = self.q[k]
        a, b = p.spans["time"]
        if "continuation" in p.spans:
            s0, s1 = p.spans["continuation"]
            return {"time": list(range(a, b)), "read": list(range(b, s0)), "continuation": list(range(s0, s1))}
        return {"time": list(range(a, b)), "read": list(range(b, len(p.input_ids)))}

    def blocks(self) -> list[int]:
        if self.e.variant == "site_criterion":
            return [0]
        if self.e.variant == "site_year_patch" and self.L.design == "allocation":
            return sorted(set(self.L.reps) | set(self.L.continue_reps))
        return list(self.L.blocks)

    def units(self, b, adapter) -> list[Unit]:
        from src.scenarios.two_holder import order_world
        if self.e.variant == "site_year_patch":
            from src.scenarios import allocation as alloc
            from src.studies.learning import allocation_queries, order_queries
            queries = ([q for q in allocation_queries(self.L, alloc.histories(b, adapter), [])
                        if q.form == "unseen" and q.columns["stratum"] == "F"]
                       if self.L.design == "allocation"
                       else [q for q in order_queries(self.L, order_world(self.lm, self.L, b)) if q.columns.get("year_pair")])
            first = {}
            for q in sorted((q for q in queries if q.columns["template"] == self.e.form), key=lambda q: q.columns["time"]):
                first.setdefault(q.unit, {}).setdefault(q.columns["period"], q)
            out = []
            for subject, periods in first.items():
                if set(periods) != {0, 1}:
                    continue
                a, d = periods[0], periods[1]
                uid = f"{b}:{adapter}:{subject}:{self.e.form}"
                keys = [f"{uid}:{q.columns['time']}" for q in (a, d)]
                for k, q in zip(keys, (a, d)):
                    self.q[k] = self.lm.tokenize(q.text, {"time": str(q.columns["time"])})
                if not self.aligned(*keys):
                    continue
                prompt = list(self.q[keys[0]].input_ids)
                cs = {h: self.lm.continuation_ids(prompt, text) for h, text in a.candidates.items()}
                out.append(Unit(uid, subject, prompt, cs, {"h0": a.labels["gold"], "h1": d.labels["gold"]},
                                {"block": b, "adapter": adapter, "form": self.e.form, "stratum": "main",
                                 "time": a.columns["time"], "source_time": d.columns["time"]}, {"keys": keys}))
            return out
        out = []
        for u in order_world(self.lm, self.L, b)["units"]:
            s, hs, t = u["subject"], u["holders"], u["t"]
            for j, tpl in enumerate(self.e.templates):
                keys = [f"{b}:{s}:{y}:Q{j}" for y in (t - 2, t + 1)]
                for k, y in zip(keys, (t - 2, t + 1)):
                    self.q[k] = self.lm.tokenize(tpl.format(subject=s, year=y), {"time": str(y)})
                ids = list(self.q[keys[0]].input_ids)
                cands = {h: self.lm.continuation_ids(ids, self.e.answer.format(holder=h, number=h.split()[-1])) for h in hs}
                if self.e.variant == "site_criterion":
                    prefix = tuple(commonprefix(list(cands.values())))
                    length = len(prefix)
                    cands, ids = {h: c[length:] for h, c in cands.items()}, ids + list(prefix)
                    for k in keys:
                        p = self.q[k]
                        self.q[k] = replace(p, input_ids=p.input_ids + prefix,
                                            spans={**p.spans, "continuation": (len(p.input_ids), len(p.input_ids) + length)})
                out.append(Unit(f"{b}:{s}:Q{j}", s, ids, cands, {"h0": hs[0], "h1": hs[1]},
                                {"block": b, "adapter": adapter, "form": f"Q{j}", "stratum": "main",
                                 "time": t - 2, "source_time": t + 1}, {"keys": keys}))
        return out

    def reader(self, keys=None):
        if self.e.variant == "site_year_patch":
            from src.core.answer.candidates import read_closed_answer

            def read(u, tokens, done):
                text = self.lm.answer_text(tokens)
                got = read_closed_answer(text, list(u.candidates), spacing_tolerant=True)["value"] if done else None
                return {"text": text, "done": done, "identity": got, "answer_form": "singleton" if got else "empty"}
            return read

        def read(u, tokens, done):
            text = self.lm.answer_text(tokens).strip()
            got = [h for h in u.candidates if self.e.answer.format(holder=h, number=h.split()[-1]) == text]
            return {"text": text, "done": done, "identity": got[0] if got else None,
                    "answer_form": "singleton" if got else "empty"}
        return read


def _route_decision(c: pd.DataFrame, routing) -> dict:
    """Crossing layer (R >= Y else R + C >= Y), larger site, read layer and latest write layer."""
    Y, R, C = (c[k] for k in "YRC")
    hit, rule = c.index[(R >= Y) & (R >= routing.min_crossing_share)], "R >= Y"
    if not len(hit):
        hit, rule = c.index[Y.notna() & (R.notna() | C.notna()) & (R.fillna(0) + C.fillna(0) >= Y)], "R + C >= Y"
    if not len(hit):
        raise ValueError("neither R nor R + C reaches Y at any layer")
    crossing = int(hit[0])
    later, writes = [l for l in sorted(routing.capture_layers) if l >= crossing], list(c.index[Y >= routing.write_share])
    if not later or not writes:
        raise ValueError("no read layer at or after the crossing, or no layer with a large enough Y share")
    site = "R" if pd.isna(C[crossing]) or (pd.notna(R[crossing]) and R[crossing] > C[crossing]) else "C"
    return {"crossing_layer": crossing, "crossing_rule": rule, "site": site, "read_layer": later[0],
            "write_layer": int(max(writes))}


def criterion_selection(est, e, out):
    """routing.json: route decision on native-swing shares per layer and site."""
    sites = {"time": "Y", "read": "R", "continuation": "C"}
    d = pd.DataFrame([{"layer": int(x["by"]["layer"]), "site": sites[x["by"]["span"]], "v": x["estimate"]} for x in est])
    c = (d.astype({"v": float}).pivot_table(index="layer", columns="site", values="v") if len(d) else pd.DataFrame())
    try:
        chosen = {**_route_decision(c.reindex(columns=list("YRC")), e.routing), "passed": True}
    except ValueError as error:
        chosen = {"passed": False, "reason": str(error)}
    (out / "routing.json").write_text(json.dumps(chosen) + "\n")


def learned_scan(ctx: Learned, out: Path, run: dict) -> None:
    """Site scan of every block's pairs under each block's adapter (rows in out/sites)."""
    from src.methods.lora import LoraRecipe, adapter_scan
    recipe = LoraRecipe.from_config(OmegaConf.to_container(ctx.L.recipe, resolve=True))
    with adapter_scan(ctx.lm, recipe, seed=0) as load:
        for b in ctx.blocks()[:ctx.e.limit_blocks or None]:
            for adapter in ctx.e.get("adapters") or [ctx.e.adapter]:
                us = ctx.units(b, adapter)[:ctx.e.limit or None]
                load(ctx.run / "adapters" / f"block{b}" / adapter / "adapter.pt")
                ctx._states.clear()
                run_study(ctx.lm, Study("scan", lambda: us, lambda x: scan_arms(ctx, x), ctx.reader(), COLUMNS,
                                        ctx.engine(None if ctx.e.get("copy") else 0)), out / "sites", run)


# ---- heads: which attention heads carry the asked time ----

def all_heads(ctx: Route) -> tuple[list, int]:
    """(every (layer, query head) of the softmax-attention layers, query heads per layer)."""
    cfg = ctx.lm.hf_model.config.get_text_config()
    return [(l, h) for l in sorted(attention_layers(ctx.lm)) for h in range(cfg.num_attention_heads)], cfg.num_attention_heads


def head_edges(ctx: Route, k, rec, hs) -> dict:
    """Key/value substitution at the time tokens of question k for the query heads hs (receivers after the time)."""
    cfg = ctx.lm.hf_model.config.get_text_config()
    g = cfg.num_attention_heads // cfg.num_key_value_heads
    return {"year": ctx.spans(k)["time"], "edge": [(l, h, "RG", rec["K"][l][h // g], rec["V"][l][h // g]) for l, h in hs]}


def recording(ctx: Route, k) -> dict:
    """Clean post-RoPE keys and values of question k at its time tokens."""
    ids = list(ctx.pos(k).input_ids)
    return record_heads(ctx.lm, ids, ctx.spans(k)["time"], [len(ids) - 1])


def head_units(ctx: Route, units, sel, dev: bool) -> list[Unit]:
    """Both directions of requalified pairs split into dev (`dev_n` or `inputs.heads_dev`) vs confirm."""
    ok = [u for u in units if all(k in sel["natives"].chosen for k in u["keys"])]
    given = set(json.loads(Path(ctx.e.inputs.heads_dev).read_text())["chosen"]["dev"]) if ctx.e.inputs.get("heads_dev") else None
    first = {u["subject"] for u in ok[:ctx.e.dev_n]} if given is None else given
    return [x for u in ok if (u["subject"] in first) == dev for b in (0, 1)
            if (x := pair_unit(ctx, u, sel["natives"], ctx.e.form, b=b))]


def head_screen(ctx: Route, units) -> Screen:
    """Single-head KV substitutions on dev pairs; selects top_k heads and layer-matched random draws."""
    A, H = all_heads(ctx)

    def study(sel):
        def arms(x):
            D = recording(ctx, x.data["source"])
            return [heads(f"E_RG@{l}.{h}", head_edges(ctx, x.data["question"], D, [(l, h)]), layer=str(l), heads=f"{l}.{h}")
                    for l, h in A]
        us = head_units(ctx, units, sel, True)
        return Study("head_scan", lambda: us, arms, ctx.reader(wanted(units)), COLUMNS, ctx.engine(0))

    def select(rows, scores, est):
        m = margin(rows, scores, "source", "base")
        shift = m - rows["unit"].map(m[rows["arm"] == "native"].groupby(rows["unit"]).first())
        d = rows.assign(v=shift)[rows["arm"] != "native"].groupby(["heads", "subject"])["v"].mean().groupby("heads").mean()
        k = int(ctx.e.top)
        S = [tuple(map(int, x.split("."))) for x in top_k(pd.DataFrame({"estimate": d, "by": [{"heads": i} for i in d.index]}), k, "heads")]
        if len(S) < k:
            return {"heads": S, "draws": [], "dev": sorted(set(rows["subject"]))}, False
        draws = layer_matched_draws(S, H, int(ctx.e.draws), ctx.e.seed_key, "heads")
        return {"heads": S, "draws": draws, "dev": sorted(set(rows["subject"]))}, True
    return Screen("heads", study, select, "top_k", params={"k": int(ctx.e.top), "draws": int(ctx.e.draws),
                                                          "seed_key": ctx.e.seed_key})


def head_confirm(ctx: Route, units):
    """Confirm chosen heads against layer-matched random sets, all_heads and identity_E."""
    def confirm(sel):
        if not ctx.e.confirm:
            return None
        h, A = sel["heads"].chosen, all_heads(ctx)[0]

        def arms(x):
            q, D, R = x.data["question"], recording(ctx, x.data["source"]), recording(ctx, x.data["question"])
            S = [tuple(v) for v in h["heads"]]
            out = [heads("all_heads", head_edges(ctx, q, D, A), screened_heads=len(A)),
                   heads("identity_E", head_edges(ctx, q, R, A)),
                   heads("heads", head_edges(ctx, q, D, S), heads="+".join(f"{l}.{v}" for l, v in S))]
            pos = ctx.pos(q)
            matched_keys = pos.year and len(pos.year) == len(pos.nonyear) and max(pos.nonyear) < min(pos.year)
            if (knockout := ctx.e.get("key_removal")) and matched_keys:
                for role, keys in knockout.items():
                    name = f"remove_keys:{keys}"
                    a = heads(name, {"year": list(pos.year), "ko": [(l, h, list(getattr(pos, keys))) for l, h in S]},
                              span=keys, heads="+".join(f"{l}.{v}" for l, v in S))
                    out.append(a if role == "treatment" else replace(a, role="control", control_kind="matched_keys",
                                                                     control_of=f"remove_keys:{knockout.treatment}"))
            return out + [replace(control(heads("heads", head_edges(ctx, q, D, [tuple(v) for v in draw])), "random_set", j),
                                  name=f"heads~random_set{j}") for j, draw in enumerate(h["draws"])]
        us = head_units(ctx, units, sel, False)
        return Study(ctx.e.name, lambda: us, arms, ctx.reader(wanted(units)), COLUMNS, ctx.engine())
    return confirm


# ---- stages ----

def run(cfg: DictConfig, out: Path) -> None:
    info = run_info(cfg)
    if cfg.study.inputs.get("reference_ids") is not None and not (
            cfg.study.variant == "cube" and cfg.study.get("relation_quotas")):
        raise ValueError("reference_ids requires the cube's relation screen")
    if cfg.study.variant in ("site_learned", "site_year_patch", "site_criterion"):
        return learned_scan(Learned(cfg), out, info)
    ctx = Route(cfg)
    v = ctx.e.variant
    if v == "composition" or ctx.e.get("access_restrictions"):
        ctx.lm.require_edge_blocks()
    if v in ("site_scan", "heads"):
        limit = None if ctx.e.get("template_forms") else ctx.e.limit
        units = plans.require(time_pairs(ctx, ctx.e.form, limit), "pair")
        if v == "site_scan":
            if ctx.e.get("template_forms"):
                return template_scan(ctx, units, out, info)
            screens, confirm = [natives_screen(ctx, wanted(units)), site_screen(ctx, units)], (lambda sel: None)
        else:
            units = sorted(units, key=lambda u: seeded_key(ctx.e.seed_key, "order", u["subject"]))
            screens, confirm = [natives_screen(ctx, wanted(units)), head_screen(ctx, units)], head_confirm(ctx, units)
    else:
        plan, build = {"cube": (cube_plan, cube_study), "displacement": (displacement_plan, displacement_study),
                       "composition": (composition_plan, composition_study)}[v]
        units = plan(ctx)
        quotas = units if ctx.e.get("relation_quotas") else None
        screens, confirm = [natives_screen(ctx, wanted(units), quotas)], build(ctx, units)
    if same_person := ctx.e.get("matched_shares"):
        confirm = lambda sel, build=confirm: build(sel) if route_direction.qualification(out)[1] else None
    selected = screen_confirm(ctx.lm, screens, confirm, out, info, B=int(ctx.e.B), seed=int(ctx.e.seed))
    if same_person and not selected["natives"].passed:
        route_direction.qualification(out)


def estimate_stage(cfg: DictConfig, out: Path) -> None:
    e = cfg.study
    source = Path(e.inputs.get("screen_run") or out)
    pairs = route_direction.qualification(out, source)[0] if e.get("matched_shares") else None
    path = Path(e.inputs.get("rows") or source / e.get("estimate_from", "confirm") / "rows.jsonl")
    if not e.estimands or not path.exists():
        return
    rows, scores = read_directions(path)
    specs = OmegaConf.to_container(e.estimands, resolve=True)
    if e.get("directions") is not None:
        rows = rows[rows["unit"].str.rsplit(":", n=1).str[-1].isin(map(str, e.directions))]
    if rows.empty:
        return
    if e.get("cube_gain_sums"):
        y = margin(rows, scores, "source", "base")
        keys = ["model", "form", "unit"]
        cube = rows[rows["arm"].isin(CODES)].assign(_margin=y).pivot(index=keys, columns="arm", values="_margin")
        total = cube["S_only"] + cube["direct_only"] - 2 * cube["native"]
        rows = rows.join(pd.DataFrame({"cube_sum": total, "cube_sum_with_mid": total + cube["mid_only"] - cube["native"]}), on=keys)
    if e.get("year_gap") is not None:
        specs.append({"name": "exact_gap_margin_gain", "statistic": "difference", "value": {"margin": ["source", "base"]},
                      "arm": {"arm": list(CELLS), "year_gap": int(e.year_gap)},
                      "against": "native", "by": ["model", "form", "stratum", "arm"]})
    if e.get("access_restrictions") and rows["arm"].eq("access_none").any():
        bank = table.score_bank(scores)
        def alias_margin(r):
            values = bank.get(r["row"], {})
            if not isinstance(r["alias_tokens"], dict):
                return np.nan
            a, b = (max((values.get(f"token:{i}", np.nan) for i in r["alias_tokens"][r["labels"][role]]), default=np.nan)
                    for role in ("base", "source"))
            return a - b
        rows["alias_margin"] = rows.apply(alias_margin, axis=1)
        cells = rows[rows["arm"].isin(f"access_{a}" for a in ACCESS)].pivot(
            index=["model", "form", "unit"], columns="arm", values="alias_margin").dropna()
        subject = cells["access_subject"] - cells["access_none"]
        final = cells["access_final"] - cells["access_none"]
        cells = cells.assign(access_sum=subject + final,
                             access_interaction=cells["access_both"] - cells["access_none"] - subject - final)
        rows = rows.merge(cells[["access_sum", "access_interaction"]], on=["model", "form", "unit"], how="left")
        rows.loc[rows["access_sum"].isna(), "alias_margin"] = np.nan
        specs += OmegaConf.to_container(e.access_estimands, resolve=True)
    if pairs is not None:
        return route_direction.estimate_shares(rows, scores, specs, pairs, e, out)
    if e.get("estimate_by_relation"):
        specs += [{**spec, "by": [*spec.get("by", []), "pid"]} for spec in specs]
    est = estimate_tables(rows, scores, specs, out, B=int(e.B),
                          seed=int(e.seed), run=run_info(cfg))
    if e.get("routing"):
        criterion_selection(est, e, out)


STAGES = {"run": run, "estimate": estimate_stage}
