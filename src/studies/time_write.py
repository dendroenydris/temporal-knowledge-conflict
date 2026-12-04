"""Write time into question states and measure which holder the model names."""
from __future__ import annotations

import re
import sys
import unicodedata
from collections import defaultdict
from functools import partial
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as sps
from omegaconf import DictConfig

from src.core import table
from src.core.known import LEGACY_CATEGORIES
from src.core.outcomes import outcome
from src.core.stats import where
from src.methods.controls import matched
from src.methods.probing import grouped_cv_proba
from src.studies.time_helpers import (YEAR_HI, YEAR_LO, boundary, reference_geometry, tenure, tenure_rank, tenures,
                                     written_years, wrong_period_target, year_clamp, year_mean)
from src.study import plans, units as su
from src.study.arms import Arm, add, compose, interchange
from src.study.runner import Study, Unit, estimate, run_info, run_study
from src.study.sites import load_sites
from src.study.units import k_folds
from src.utils.hashing import seeded_key

COLUMNS = {"donor": str, "own_time": bool, "target": str, "host_kind": str, "source_offset": int, "time_w": int, "pair": str,
           "gold_by_year": dict, "window_holders": list, "natives": dict, "references": list, "anchors": list, "foreign": list}
WINDOW = re.compile(r"window[+-]\d+@\w+")


@where
def native_wrong_period(rows):
    """Units whose native answer names the wrong-period holder."""
    n = rows[(rows["arm"] == "native") & (rows["identity"] == rows["labels"].map(lambda d: (d or {}).get("wp")))]
    return rows["unit"].isin(set(n["unit"]))


@where
def has_time_w(rows):
    """Hosts whose answered holder's time T_w is known."""
    return rows["time_w"].notna()


# ---- the tenure map of a window scan: one write per year around the asked time ----

def _host(rows) -> dict:
    """(model, unit) -> the host (kind, gold, time, T_w, gold by year, references) and its map {year: the history's
    holder the window write at that year names, or None}, with the window rows by year."""
    out = {}
    for (m, u), g in rows.groupby(["model", "unit"], sort=False):
        x = g.iloc[0]
        G = {int(y): h for y, h in (x.get("gold_by_year") or {}).items()}
        held = {h for h in G.values() if h}
        win = g[g["arm"].map(lambda a: bool(WINDOW.fullmatch(str(a))))]
        mp = {int(y): (i if i in held and m_ is None else None) for y, i, m_ in zip(win["source_time"], win["identity"], win["missing"])}
        out[(m, u)] = {"kind": x["host_kind"], "gold": (x["labels"] or {}).get("gold"), "year": int(x["time"]),
                       "T_w": None if x["time_w"] is None else int(x["time_w"]), "G": G, "map": mp,
                       "window_holders": set(x.get("window_holders") or ()),
                       "refs": list(x.get("references") or []), "rows": dict(zip(win["source_time"].astype(int), win.index)),
                       "natives": {int(y): c for y, c in (x.get("natives") or {}).items()}, "history": x["history"],
                       "subject": x["subject"], "model": m}
    return out


def _per_host(rows, values) -> pd.Series:
    """values(host, hosts) -> [value, ...] (one per reference row) placed on the host's first window rows."""
    hs, out = _host(rows), pd.Series(np.nan, index=rows.index)
    for k, h in hs.items():
        idx = [h["rows"][y] for y in sorted(h["rows"])]
        for i, v in zip(idx, values(h, hs)):
            out[i] = np.nan if v is None else float(v)
    return out


def _boundaries(h, hs):
    """Boundary fits of a host's map against each reference wrong-period row ([year, T_w] of the same history and
    gold holder; a wrong-period host is its own reference)."""
    refs = [(h["year"], h["T_w"])] if h["kind"] == "wrong_period_known" else h["refs"]
    out = []
    for year, T_w in refs:
        geo = reference_geometry(h["G"], {"gold": h["gold"], "year": int(year), "T_w": T_w})
        if geo:
            out.append(boundary(h["map"], geo, h["year"]))
    return out


@outcome
def map_boundary(rows, scores, field):
    """Per host and reference row, from the step fit of gold against not-gold along the reference's orientation:
    inward or wrong_side indicators, the midpoint of a finite interval, or its possibly censored lower endpoint."""
    get = {"inward": lambda f: f["delta"][0] > 0,
           "wrong_side": lambda f: f["T_wrong_side"] == "yes",
           "midpoint": lambda f: np.mean(f["delta"]) if np.isfinite(f["delta"]).all() else None,
           "lower": lambda f: f["delta"][0]}[field]
    return _per_host(rows, lambda h, hs: [None if "insufficient" in f else get(f) for f in _boundaries(h, hs)])


@outcome
def map_tau(rows, scores):
    """Kendall tau_b of the written year against the tenure order of the named holder (hosts naming >= 2 holders)."""
    def tau(h, hs):
        vy = [y for y in sorted(h["map"]) if h["map"][y] is not None]
        if len({h["map"][y] for y in vy}) < 2:
            return [None]
        tn = tenures(h["G"])
        return [sps.kendalltau(vy, [tenure_rank(tn, h["map"][y], y) for y in vy]).statistic]
    return _per_host(rows, tau)


@outcome
def map_gold_any(rows, scores):
    """1 if the window writes name the gold holder at one year at least."""
    return _per_host(rows, lambda h, hs: [any(v == h["gold"] for v in h["map"].values())])


@outcome
def native_wrong(rows, scores):
    """At the year of a window write with a gold holder that is no host's asked time in the history (`anchors`): 1 if
    the history's native answer there is wrong-period, 0 if correct."""
    def z(arm, y, g, n, anchors, asked):
        if (not WINDOW.fullmatch(str(arm)) or y is None or int(y) == asked or int(y) in (anchors or ())
                or not (g or {}).get(str(int(y)))):
            return np.nan
        c = (n or {}).get(str(int(y)))
        return 1.0 if c == "wrong_period" else 0.0 if c == "correct" else np.nan
    return pd.Series([z(*x) for x in zip(rows["arm"], rows["source_time"], rows["gold_by_year"], rows["natives"],
                                         rows["anchors"], rows["time"])], index=rows.index)


@where
def foreign_ge5(rows):
    """Hosts with at least five era-matched foreign names."""
    return rows["foreign"].map(lambda f: len(f or ()) >= 5)


@outcome
def edge_drop(rows, scores, quantity="gold", minus=None, mismatch=False):
    """Within-host score drops across tenure edges, optionally net of a control or mismatched recipient."""
    by = table.score_bank(scores)
    units = {k: g for k, g in rows.groupby(["model", "unit"], sort=False)}

    def s(g, y, c, kind, gold, foreign):
        name = f"window{y - c:+d}@band"
        r = g[(g["arm"] == name) if kind is None else ((g["control_of"] == name) & (g["control_kind"] == kind))]
        if r.empty:
            return np.nan
        row = r.iloc[0]["row"]
        v = by.get(row, {}).get(gold, np.nan)
        return v - np.mean([by.get(row, {}).get(f, np.nan) for f in foreign]) if quantity == "gold_minus_foreign" else v

    def value(g, y, c, gold, foreign):
        v = s(g, y, c, None, gold, foreign)
        return v - s(g, y, c, minus, gold, foreign) if minus else v

    def drops(h):
        g = units[(h["model"], h["unit"])]
        G, c, gold = h["G"], h["year"], h["gold"]
        t = tenure(G, gold, c)
        if t is None or (quantity == "gold_minus_foreign" and not h["foreign"]):
            return []
        inside = lambda y: None if G.get(y) is None else G[y] == gold
        pairs = [(i, o) for k in range(1, 4) for i, o in ((t[0] + k - 1, t[0] - k), (t[1] - k + 1, t[1] + k))
                 if (inside(i), inside(o)) == (True, False)]
        other = units.get((h["model"], f"{h['unit']}|mismatch")) if mismatch else None
        out = []
        for i, o in pairs:
            v = value(g, i, c, gold, h["foreign"]) - value(g, o, c, gold, h["foreign"])
            if mismatch:
                v = v - (value(other, i, c, gold, ()) - value(other, o, c, gold, ())) if other is not None else np.nan
            out.append(v)
        return [x for x in out if not np.isnan(x)]

    hs = {k: dict(h, unit=k[1], foreign=list(units[k].iloc[0].get("foreign") or [])) for k, h in _host(rows).items()
          if units[k].iloc[0].get("question") != "mismatch"}
    out = pd.Series(np.nan, index=rows.index)
    for k, h in hs.items():
        v = drops(h)
        if v:
            out[units[k].index[0]] = float(np.mean(v))
    return out


def _features(rows, scores, hs, parts):
    """Per window row: continuous [handover distance, tenure length, |y - c|; rival margin, run distance] and
    indicators [relation one-hot; neighbour categories; map differs from gold, NA flags, gold absent]."""
    by = table.score_bank(scores) if scores is not None else {}
    cont, ind, rel = [], [], []
    for i, r in rows.iterrows():
        h, y = hs[(r["model"], r["unit"])], int(r["source_time"])
        G, mp, g = h["G"], h["map"], h["G"][y]
        c, d = [], []
        if "struct" in parts:
            hand = [(p + q) / 2 for p, q in zip(sorted(G), sorted(G)[1:]) if G[p] != G[q]]
            ty = tenure(G, g, y)
            c += [min(abs(y - b) for b in hand) if hand else 0.0, float(ty[1] - ty[0] + 1) if ty else 0.0, float(abs(y - h["year"]))]
        if "nb" in parts:
            for k in (-1, 1):
                cat = h["natives"].get(y + k)
                d += [cat == "correct", cat == "wrong_period", cat not in ("correct", "wrong_period", None), cat is None]
        if "map" in parts:
            s = by.get(r["row"], {})
            others = [v for k, v in s.items() if k != g and k in h["window_holders"]]
            margin = max(others) - s[g] if r["missing"] is None and g in s and others else np.nan
            valid = (x for x in sorted(mp) if mp[x] is not None)
            runs = [list(ys) for holder, ys in groupby(valid, mp.get) if holder == g]
            dist = np.nan
            if runs:
                q = min(runs, key=lambda q: (0 if q[0] <= y <= q[-1] else min(abs(y - q[0]), abs(y - q[-1])), q[0]))
                dist = -min(y - q[0], q[-1] - y) if q[0] <= y <= q[-1] else min(abs(y - q[0]), abs(y - q[-1]))
            m = mp.get(y)
            d += [m is not None and m != g, m is None, np.isnan(margin), np.isnan(dist), not runs]
            c += [margin, dist]
        cont.append(c)
        ind.append(d)
        rel.append(h["history"].rsplit("_", 1)[-1])
    return np.array(cont, float).reshape(len(rows), -1), np.array(ind, float).reshape(len(rows), -1), np.array(rel)


@outcome
def map_risk(rows, scores, features, cv):
    """Subject-held-out probability of a native wrong-period answer at a window year."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    y = native_wrong(rows, scores)
    out = pd.Series(np.nan, index=rows.index)
    for m, r in rows[y.notna()].groupby("model"):
        if len(r) < 10 or y[r.index].nunique() < 2:
            continue
        C, D, rel = _features(r, scores, _host(rows[rows["model"] == m]), features)
        blocks, transforms = [C, D], []
        if C.shape[1]:
            scale = make_pipeline(StandardScaler(), SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True))
            transforms.append(("scaled", scale, list(range(C.shape[1]))))
        if "rel" in features:
            transforms.append(("relation", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                               [C.shape[1]]))
            blocks.insert(1, rel[:, None].astype(object))
        indicators = list(range(C.shape[1] + ("rel" in features), sum(b.shape[1] for b in blocks)))
        if indicators:
            transforms.append(("indicators", "passthrough", indicators))
        fold = k_folds(r["subject"], f"{cv['key']}|{cv['model'] or m}", int(cv["folds"]), tag="scan-cv")
        w = 1.0 / r["subject"].map(r["subject"].value_counts()).to_numpy(float)
        model = Pipeline([("features", ColumnTransformer(transforms)),
                          ("logit", LogisticRegression(C=1.0, max_iter=1000, tol=1e-10))])
        classes, p = grouped_cv_proba(np.column_stack(blocks).astype(object), y[r.index], r["subject"].map(fold),
                                      model, weights=w)
        if 1 in classes:
            out[r.index] = np.round(p[:, list(classes).index(1)], 9)
        else:
            out[r.index] = np.where(np.isnan(p[:, 0]), np.nan, 0.0)
    return out


class Context:
    """Host pools and captured states for writes routed through a saved frames run."""

    def __init__(self, cfg: DictConfig):
        from src.models import load_model
        e = self.e = cfg.study
        self.model, self.model_name = load_model(cfg.model), cfg.model.name
        self.frames = su.FramesRun(e.inputs.frames_run, self.model)
        self.key, self.sites, self.q = self.frames.key, self.frames.sites, self.frames.questions
        self.fold, self.inner = self.frames.fold, self.frames.inner
        if e.get("target_rule") not in (None, "incumbent"):
            raise ValueError("time writes require the incumbent planning labels of the frames run")
        t = self.frames.known.table
        self.subject = dict(zip(t["history"], t["subject"]))
        self.relation = dict(zip(t["history"], t["relation_pid"]))
        self.gold, self.cor, self.correct_at = defaultdict(dict), defaultdict(dict), defaultdict(list)
        for r in t.itertuples():
            self.gold[r.history][int(r.time)] = r.holder
        for r in t[(t["relation"] == "asked") & t["holder"].notna()].itertuples():
            self.cor[r.history][int(r.time)] = r.holder
            self.correct_at[int(r.time)].append(r.id)
        self.row = {r.id: {"state_id": r.id, "history_id": r.history, "subject_id": r.subject, "year": int(r.time),
                           "fold": self.fold[r.subject], "inner": self.inner[r.subject], "gold": r.holder, "w": r.answer,
                           "relation": r.relation} for r in t.itertuples()}
        self.max_new, self.stop_text, self.batch = self.model.new_tokens(int(e.get("max_new", 24))), self.q.stop_text, int(e.get("batch", 64))
        self._states = None
        self.verified_correct = None

    def nearest(self, h, T, keep):
        ys = [y for y, g in self.gold[h].items() if y != T and keep(g, y)]
        return min(ys, key=lambda y: (abs(y - T), y)) if ys else None

    def wrong_period(self) -> list[dict]:
        """Wrong-period rows with T_w; stratum known when the gold holder is answered correctly elsewhere in the history."""
        out = []
        for r in self.row.values():
            if r["relation"] != "other_holder" or not r["w"] or not r["gold"]:
                continue
            h = r["history_id"]
            out.append({**r, **wrong_period_target(self.gold[h], self.cor[h], r["year"], r["gold"], r["w"])})
        return out

    def correct(self) -> list[dict]:
        """Native-correct rows with T_w, the nearest year of another correctly answered holder, and its holder."""
        out = []
        for r in self.row.values():
            if r["relation"] == "asked" and r["gold"]:
                h, T = r["history_id"], r["year"]
                Tw = self.nearest(h, T, lambda g, y: y in self.cor[h] and g != r["gold"])
                out.append({**r, "T_w": Tw, "gold_Tw": self.cor[h].get(Tw)})
        return out

    def donors(self, w, y, n=2) -> list:
        """Correct rows at year y of the host's fold and another inner fold, aligned at R; the first n in seeded order."""
        cand = [x for x in self.correct_at.get(y, []) if self.row[x]["fold"] == w["fold"] and self.row[x]["inner"] != w["inner"]
                and self.row[x]["subject_id"] != w["subject_id"]]
        cand = sorted(cand, key=lambda x: seeded_key(self.key, "W2", w["state_id"], x))
        if w.get("donor_candidates") is not None:
            cand = cand[:w["donor_candidates"]]
            if self.verified_correct is not None:
                cand = [x for x in cand if x in self.verified_correct]
        return [x for x in cand if self.q.aligned(w["state_id"], x)][:n]

    def frame(self, site, fold):
        """(frame id, M_T frame of the other fold at a site or None, its arm columns)."""
        fid = self.frames.frame_id(site, 1 - fold)
        B = self.frames.bases(site, 1 - fold)
        return fid, B, {"frame": fid, "layer": ",".join(map(str, sorted(B)))} if B is not None else {}

    def capture(self, sids):
        layers = sorted({l for v in self.sites.values() for l in v})
        self._states = su.States.capture(self.model, self.q, sorted(set(sids)), layers, self.out / "states", batch=self.batch)

    def state(self, l, sid):
        return self._states.get(l, sid)

    def prototype(self, l, w, y):
        """Mean state at year y over the correct rows of the host's fold in the other inner folds (>= 3 rows of
        >= 3 subjects), or None."""
        xs = [x for x in self.correct_at.get(y, []) if self.row[x]["fold"] == w["fold"] and self.row[x]["inner"] != w["inner"]]
        if len(xs) < 3 or len({self.row[x]["subject_id"] for x in xs}) < 3:
            return None
        return torch.stack([self.state(l, x) for x in xs]).mean(0)

    def needed(self, hosts) -> list:
        """States the writes read: the hosts, donors at every year of their histories, prototype rows at those years."""
        out = {w["state_id"] for w in hosts}
        for w in hosts:
            ys = {w["T_w"]} if w.get("donor_candidates") is not None else set(self.gold[w["history_id"]])
            for rule in {"window", "edges"} & set(self.e.written):
                ys |= set(scan_years(self.gold[w["history_id"]], w, rule, self.e.written[rule]))
            for y in ys:
                out |= set(self.donors(w, y))
        if {"contrast", "mid_complement"} & set(self.e.written):
            out |= {x for w in hosts for y in self.gold[w["history_id"]] for x in self.correct_at.get(y, [])
                    if self.row[x]["fold"] == w["fold"]}
        return sorted(out)


def hosts(ctx, kind: str, limit) -> list[dict]:
    """Select a wrong-period or native-correct host panel, retaining the wrong-period references of matched hosts."""
    def one_per_subject(rs, tag):
        by = defaultdict(list)
        for r in rs:
            by[r["subject_id"]].append(r)
        return [min(v, key=lambda r: seeded_key(ctx.key, tag, r["state_id"])) for _, v in sorted(by.items())]
    if kind == "mirror":
        rows = one_per_subject([r for r in ctx.correct() if r["T_w"] is not None], "mirror")
    elif kind == "native_correct":
        spec = ctx.e.native_correct
        by = defaultdict(list)
        for r in ctx.correct():
            by[r["subject_id"]].append(r)
        rows = []
        for rs in by.values():
            ordered = sorted(rs, key=lambda r: seeded_key(ctx.key, spec.plan_key, "ablation", r["state_id"]))
            rows.extend(dict(r, donor_candidates=int(spec.donor_candidates))
                        for r in ordered[:int(spec.per_subject)] if r["T_w"] is not None)
    elif kind == "not_elicited_one":
        rows = one_per_subject([w for w in ctx.wrong_period() if w["stratum"] == "not_elicited"], "scan-ne")
    elif kind == "matched_correct":
        by = defaultdict(list)
        for w in hosts(ctx, "wrong_period_known", None):
            fs = ctx.nearest(w["history_id"], w["year"], lambda g, y, w=w: g == w["gold"] and ctx.cor[w["history_id"]].get(y) == g)
            if fs is not None:
                by[f"{w['history_id']}:{fs}"].append(w)
        rows = []
        for sid, ws in sorted(by.items()):
            w0 = min(ws, key=lambda w: w["state_id"])
            rows.append({**ctx.row[sid], "gold": w0["gold"], "w": w0["w"], "T_w": w0["T_w"],
                         "references": [[w["year"], w["T_w"]] for w in sorted(ws, key=lambda w: w["state_id"])]})
    else:
        stratum = "known" if kind == "wrong_period_known" else "not_elicited"
        rows = [w for w in ctx.wrong_period() if w["stratum"] == stratum and w["T_w"] is not None]
    return plans.first_subjects(sorted(rows, key=lambda r: r["state_id"]), limit)


def scan_years(G, w, rule, spec) -> list:
    """Written years of a scan rule: window, every history year within k of the asked time c; edges, c-2..c+2 and three
    years inside and outside each edge of the gold tenure."""
    c = w["year"]
    t = written_years(G, w["gold"], c, None)
    if t is None:
        return []
    if rule == "window":
        return [y for y in range(max(c - int(spec.k), YEAR_LO), min(c + int(spec.k), YEAR_HI) + 1) if y in G]
    s_, e_ = t["tenure"]
    return [y for y in sorted(set(range(c - 2, c + 3)) | set(range(s_ - 3, s_ + 3)) | set(range(e_ - 2, e_ + 4)))
            if YEAR_LO <= y <= YEAR_HI]


def window_arms(ctx, w, kind, spec, site, positions, years, recipient=None) -> list:
    """Donor writes by year offset, with the configured second donors and controls for this host panel."""
    fid, B, cols = ctx.frame(site, w["fold"])
    c = w["year"]
    if B is None:
        return []
    out = []
    for y in years:
        donors = ctx.donors(recipient or w, y)
        if not donors and recipient is None:
            out.append(Arm(f"window{y - c:+d}@{site}", op="interchange", build=lambda rec, measured: "no aligned donor",
                           columns={**cols, "source_time": y, "source_offset": y - c}))
        for slot, donor in zip(("", "/b"), donors if y - c in (spec.get("second") or ()) else donors[:1]):
            a = interchange(f"window{y - c:+d}@{site}{slot}", B, {l: ctx.state(l, donor) for l in B}, positions, **cols,
                            source="donor", source_unit=donor, source_time=y, source_offset=y - c,
                            **({"own_time": True} if y == c and not slot else {}))
            out.append(a)
            if not slot:
                out += [matched(a, k, 104, name=f"{a.name}~{k}" + ("/104" if k == "width" else ""))
                        for k, at in spec.controls.items() if at == "every" or y - c in (at.get(kind) or ())]
    return out


def mismatch_of(ctx, w, pool, years):
    """A token-aligned recipient with the same relation and fold, preferring the same inner fold."""
    gold, name = w["gold"], su_norm(ctx.q.canon.get(w["gold"], ""))
    cands = []
    for x, _ in pool:
        own = set(ctx.q.holders(x["state_id"])) | {ctx.gold[x["history_id"]].get(y) for y in years} - {None}
        if (x["subject_id"] != w["subject_id"] and x["fold"] == w["fold"] and ctx.relation[x["history_id"]] == ctx.relation[w["history_id"]]
                and gold not in own and name not in {su_norm(ctx.q.canon.get(q, "")) for q in own}
                and ctx.q.aligned(w["state_id"], x["state_id"])):
            cands.append(x)
    return min(cands, key=lambda x: (x["inner"] != w["inner"], seeded_key(ctx.key, w["state_id"], "mismatch", x["state_id"])),
               default=None)


def foreign_names(ctx, w, n) -> list:
    """Up to n holders of the same relation in other subjects' histories whose one tenure covers the whole gold tenure,
    absent from the host's history (identity and name), in seeded order."""
    t = written_years(ctx.gold[w["history_id"]], w["gold"], w["year"], None)
    if t is None:
        return []
    (s_, e_), own = t["tenure"], ctx.q.holders(w["state_id"])
    names = {su_norm(ctx.q.canon.get(q, "")) for q in own}
    out = set()
    for h, G in ctx.gold.items():
        if ctx.relation[h] != ctx.relation[w["history_id"]] or ctx.subject[h] == w["subject_id"]:
            continue
        out |= {q for q, a, b in tenures(G) if a <= s_ and b >= e_ and q not in own and q in ctx.q.canon
                and su_norm(ctx.q.canon[q]) not in names}
    return sorted(out, key=lambda q: seeded_key(ctx.key, w["state_id"], "foreign", q))[:n]


def su_norm(s) -> str:
    return unicodedata.normalize("NFKC", s).casefold().strip()


def beyond_year(G, w, elicited, max_gap=2):
    """Midpoint and identity of the first eligible tenure on the side away from T_w."""
    wy = written_years(G, w["gold"], w["year"], w["T_w"])
    if wy is None or w["T_w"] == w["year"]:
        return None, None
    s, e = wy["tenure"]
    step = -1 if w["T_w"] > w["year"] else 1
    y, gap, h3 = (s - 1 if step < 0 else e + 1), 0, None
    while YEAR_LO <= y <= YEAR_HI and y in G:
        if G[y] is None:
            gap += 1
            if gap > max_gap:
                break
        elif G[y] != w["gold"]:
            h3 = G[y]
            break
        y += step
    if h3 is None or h3 == w["w"] or h3 not in elicited:
        return None, h3
    return written_years(G, h3, y, None)["mid"], h3


def written_year(ctx, w, rule: str, target: str):
    """The year a rule writes on host w (None: no such year), for the target tenure (own: the valid holder's; other:
    the T_w holder's, on mirror rows). toward<k> / away<k> stay inside the gold tenure."""
    T, Tw = w["year"], w["T_w"]
    G = ctx.gold[w["history_id"]]
    if rule == "same_time":
        return T
    if rule == "wrong_period_time":
        return Tw
    if rule == "beyond":
        return beyond_year(G, w, set(ctx.cor[w["history_id"]].values()))[0]
    if rule in ("mid", "far"):
        wy = written_years(G, w["gold"], T, Tw) if target == "own" else written_years(G, w["gold_Tw"], Tw, T)
        return None if wy is None else wy[rule]
    for d in ("toward", "away"):
        if rule.startswith(d):
            y = T + int(rule[len(d):]) * (1 if (Tw > T) == (d == "toward") else -1)
            wy = written_years(G, w["gold"], T, Tw)
            return y if wy and wy["tenure"][0] <= y <= wy["tenure"][1] else None
    raise ValueError(rule)


def complement_arms(ctx, w, site, positions) -> list:
    """The out-of-frame part of mu(mid) - mu(T) (mid of the gold tenure; year prototypes of the host's fold, other inner
    folds), added at the main layer."""
    fid, B, cols = ctx.frame(site, w["fold"])
    mid = written_year(ctx, w, "mid", "own")
    if B is None or mid is None:
        return []
    D = {}
    for l in B:
        mm, mt = ctx.prototype(l, w, mid), ctx.prototype(l, w, w["year"])
        if mm is None or mt is None:
            return []
        D[l] = mm - mt
    return [add(f"mid_complement@{site}", D, positions, bases=B, part="out", **cols, source="prototype", source_time=mid,
                source_offset=mid - w["year"])]


def contrast_arms(ctx, w, site, positions) -> list:
    """Held-out year-prototype difference, added inside and outside the main frame or inside the band."""
    fid, B, cols = ctx.frame(site, w["fold"])
    if B is None:
        return []
    D = {}
    for l in B:
        mt, mw = ctx.prototype(l, w, w["year"]), ctx.prototype(l, w, w["T_w"])
        if mt is None or mw is None:
            return []
        D[l] = mt - mw
    cols = dict(cols, source="contrast", source_time=w["T_w"])
    if site == "band":
        return [interchange("contrast@band", B, {l: ctx.state(l, w["state_id"]) + D[l] for l in B}, positions, own_time=True,
                            **cols)]
    return [add("contrast@star", D, positions, bases=B, part="in", own_time=True, **cols),
            add("contrast_out@star", D, positions, bases=B, part="out", **cols)]


def donor_arms(ctx, w, rule, site, target, slots, positions) -> list:
    fid, B, cols = ctx.frame(site, w["fold"])
    y = written_year(ctx, w, rule, target)
    if B is None or y is None:
        return []
    out = []
    for slot, donor in zip(slots, ctx.donors(w, y)):
        name = f"{rule}@{site}" + (f"/{target}" if target != "own" else "")
        out.append(interchange(name, B, {l: ctx.state(l, donor) for l in B}, positions, **cols, source="donor",
                               source_unit=slot, source_time=y, target=target, source_offset=y - w["year"],
                               donor=donor,
                               **({"own_time": True} if rule == "same_time" and target == "own" and slot == "a" else {})))
    return out


def arms_of(ctx, e: DictConfig, w, kind, recipient=None):
    positions = ctx.q.R((recipient or w)["state_id"])
    targets = ("own", "other") if kind == "mirror" else ("own",)
    out = []
    for rule, spec in e.written.items():
        if kind not in spec.get("hosts", e.hosts):
            continue
        own = (spec.get("per_host") or {}).get(kind) or {}     # a host kind's own sites and slots
        for site in own.get("sites", spec.sites):
            if rule in ("window", "edges"):
                years = scan_years(ctx.gold[w["history_id"]], w, rule, spec)
                out += window_arms(ctx, w, kind, spec, site, positions, years, recipient)
                continue
            if rule == "contrast":
                writes = contrast_arms(ctx, w, site, positions)
            elif rule == "mid_complement":
                writes = complement_arms(ctx, w, site, positions)
            else:
                slots = list(own.get("slots", spec.slots))
                writes = [a for t in spec.get("targets", targets) for a in donor_arms(ctx, w, rule, site, t, slots, positions)]
            for a in writes:
                out.append(a)
                for k, seeds in spec.controls.items():
                    out += [matched(a, k, s, name=f"{a.name}~{k}" + (f"/{s}" if len(seeds) > 1 else "")) for s in seeds]
    return out


def unit_of(ctx, e, w, kind) -> Unit:
    sid = w["state_id"]
    correct = kind in ("mirror", "native_correct")
    other = w["gold_Tw"] if correct else w["w"]
    labels = {"gold": w["gold"], ("corr" if correct else "wp"): other}
    if "beyond" in e.written and not correct:
        h3 = beyond_year(ctx.gold[w["history_id"]], w, set(ctx.cor[w["history_id"]].values()))
        labels["h3"] = h3[1] if h3[0] is not None else None
    labels = {k: v for k, v in labels.items() if v}
    qids = list(dict.fromkeys(labels.values()))
    cols = {"history": w["history_id"], "fold": w["fold"], "time": w["year"], "form": e.form, "stratum": kind,
            "host_kind": kind, "time_w": w.get("T_w")}
    G = ctx.gold[w["history_id"]]
    for rule in {"window", "edges"} & set(e.written):
        years = scan_years(G, w, rule, e.written[rule])
        qids = list(dict.fromkeys(qids + [G[y] for y in years if G.get(y)]))
        cols["gold_by_year"] = {str(y): g for y, g in G.items()}
    if "window" in e.written:
        cols["window_holders"] = sorted({G[y] for y in scan_years(G, w, "window", e.written.window) if G[y]})
        cols.update(references=w.get("references"), anchors=sorted(ctx.anchors.get(w["history_id"], ())),
                    natives={str(r["year"]): LEGACY_CATEGORIES.get(r["relation"], r["relation"]) for r in ctx.row.values()
                             if r["history_id"] == w["history_id"]})
    if e.get("foreign"):
        cols["foreign"] = foreign_names(ctx, w, int(e.foreign))
        qids = list(dict.fromkeys(qids + cols["foreign"]))
    return Unit(id=sid, subject=w["subject_id"], prompt=ctx.q.ids(sid), candidates=dict(zip(qids, ctx.q.conts(sid, qids))),
                labels=labels, columns=cols)


def mismatch_unit(ctx, u: Unit, rec) -> Unit:
    """The host's unit read on its mismatched recipient's question: the host's candidates and gold label."""
    r = rec["state_id"]
    return Unit(id=f"{u.id}|mismatch", subject=u.subject, prompt=ctx.q.ids(r), labels={"gold": u.labels["gold"]},
                candidates=dict(zip(u.candidates, ctx.q.conts(r, list(u.candidates)))),
                columns={**u.columns, "question": "mismatch", "pair": u.id, "foreign": None})


# ---- restoration: the asked time removed, a time prototype added back at the read positions ----

def correct_pairs(ctx, limit) -> list[dict]:
    """Per history the closest two years answered correctly with distinct holders (ties in seeded order), as two
    orientations: the asked year, v its holder and o the holder of the other year."""
    sid = {(r["history_id"], r["year"]): s for s, r in ctx.row.items()}
    out = []
    for h, by in sorted(ctx.cor.items()):
        pairs = [(b - a, seeded_key(ctx.key, "pair", h, a, b), a, b) for a in by for b in by if a < b and by[a] != by[b]]
        if pairs:
            _, _, a, b = min(pairs)
            out += [{**ctx.row[sid[(h, x)]], "pair": h, "v": by[x], "o": by[y], "years": (a, b)} for x, y in ((a, b), (b, a))]
    return plans.first_subjects(out, limit)


class Removal:
    """Remove the asked time through an edge cut or an aligned-year mean clamp."""

    def __init__(self, ctx, kind):
        self.ctx, self.kind, self.n = ctx, kind, len(ctx.model.layers)
        self.by_history = defaultdict(list)
        for s, r in ctx.row.items():
            self.by_history[r["history_id"]].append(s)

    def edits(self, sid, leave):
        """(patches, edges) of the removal, or None (clamp: no aligned year)."""
        q, p = self.ctx.q, self.ctx.q.pos(sid)
        if self.kind == "cut":
            return [], [p.block_edges("AG", "Y", 0, self.n)]
        ids, Y = q.ids(sid), list(p.year)
        years = [[q.ids(x)[i] for i in Y] for x in self.by_history[self.ctx.row[sid]["history_id"]]
                 if self.ctx.row[x]["year"] not in leave and list(q.pos(x).year) == Y and len(q.ids(x)) == len(ids)
                 and all(a == b for i, (a, b) in enumerate(zip(q.ids(x), ids)) if i not in Y)]
        return (year_clamp(Y, *year_mean(self.ctx.model, ids, Y, years)), []) if years else None

    def component(self, sid, leave, layers):
        """[layers, |R|, d]: the states at the read positions minus those with the time removed."""
        from src.interventions import capture
        got = self.edits(sid, leave)
        if got is None:
            return None
        ids, R = [self.ctx.q.ids(sid)], self.ctx.q.R(sid)
        causal = self.kind == "cut"
        plain = capture(self.ctx.model, ids, R, layers=layers, causal=causal)[:, 0]
        return plain - capture(self.ctx.model, ids, R, layers=layers, patches=[got[0]] if got[0] else None,
                               edges=[got[1]] if got[1] else None, causal=causal)[:, 0]


def restoration(ctx, e, hosts_):
    """Restore the asked year's prototype after removal, using aligned correct donors disjoint in subject and holder."""
    r = e.restoration
    layers = list(load_sites(ctx.model_name)["restoration_layers"])
    rm = Removal(ctx, r.reference)
    key = lambda s: tuple(ctx.q.ids(s)[p] for p in ctx.q.R(s))
    need = {(key(w["state_id"]), w["year"]) for w in hosts_}
    bank = defaultdict(list)     # (read tokens, year) -> [(subject, gold, component [layers, |R|, d])]
    for s, x in ctx.row.items():
        if x["relation"] == "asked" and x["gold"] and (key(s), x["year"]) in need:
            c = rm.component(s, {x["year"]}, layers)
            if c is not None:
                bank[(key(s), x["year"])].append((x["subject_id"], x["gold"], c.half()))

    def prototype(w):
        own = ctx.q.holders(w["state_id"])
        cs = [(s, c) for s, g, c in bank.get((key(w["state_id"]), w["year"]), []) if s != w["subject_id"] and g not in own]
        return torch.stack([c for _, c in cs]).float().mean(0) if len({s for s, _ in cs}) >= int(r.min_subjects) else None
    by_id = {f"{w['pair']}:{w['year']}": w for w in hosts_}

    def unit(w):
        sid, labels = w["state_id"], {"v": w["v"], "o": w["o"]}
        return Unit(id=f"{w['pair']}:{w['year']}", subject=w["subject_id"], prompt=ctx.q.ids(sid), labels=labels,
                    candidates=dict(zip(labels.values(), ctx.q.conts(sid, list(labels.values())))),
                    columns={"history": w["history_id"], "pair": w["pair"], "time": w["year"], "form": e.form,
                             "host_kind": "correct_pair"}, data={"sid": sid})

    def arms(u):
        w = by_id[u.id]
        got = rm.edits(w["state_id"], set(w["years"]))
        if got is None:
            return [Arm("cut", role="reference", build=lambda rec, m=None: "no aligned year")]
        cut = Arm("cut", op="cut", role="reference", build=lambda rec, m=None: got, columns={"op": "cut"})
        T = prototype(w)
        out = [cut]
        for i, l in enumerate(layers):
            cols = dict(source="prototype", source_time=w["year"], layer=str(l))
            out.append(compose(f"cut+same_time@{l}", cut, add("same_time", {l: T[i]}, ctx.q.R(w["state_id"]), **cols))
                       if T is not None else Arm(f"cut+same_time@{l}", op="cut+add", columns={"op": "cut+add", **cols},
                                                 build=lambda rec, m=None: "no prototype"))
        return out
    return [unit(w) for w in hosts_], arms


# ---- repair: the time component of a donor's question about the asked time, on native wrong-period answers ----

def write_span(q, sid) -> list:
    """The first time token through the final token."""
    p = q.pos(sid)
    return list(range(min(p.year), p.final + 1))


def repair_hosts(ctx, route, limit) -> list[dict]:
    """One wrong-period host per subject, with an aligned donor holding one identity throughout T to T_w."""
    sid = {(r["history_id"], r["year"]): s for s, r in ctx.row.items()}
    lined = (lambda w, d: ctx.q.aligned(w, d)) if route == "component" else (
        lambda w, d: [ctx.q.ids(w)[i] for i in write_span(ctx.q, w) if i not in ctx.q.pos(w).year]
        == [ctx.q.ids(d)[i] for i in write_span(ctx.q, d) if i not in ctx.q.pos(d).year]
        and write_span(ctx.q, w) == write_span(ctx.q, d) and list(ctx.q.pos(w).year) == list(ctx.q.pos(d).year))

    def donor(w):
        T, Tw, own = w["year"], w["T_w"], ctx.q.holders(w["state_id"])
        cands = []
        for h, by in ctx.cor.items():
            g = by.get(T)
            if (g is None or by.get(Tw) != g or ctx.subject[h] == w["subject_id"] or ctx.relation[h] != ctx.relation[w["history_id"]]
                    or g in own or any(ctx.gold[h].get(y) != g for y in range(min(T, Tw), max(T, Tw) + 1))):
                continue
            if all(lined(w["state_id"], sid[(h, y)]) for y in ((T,) if route == "component" else (T, Tw))):
                cands.append(h)
        return min(cands, key=lambda h: seeded_key(ctx.key, "repair", w["state_id"], h), default=None)
    by = defaultdict(list)
    for w in ctx.wrong_period():
        if w["T_w"] is not None:
            by[w["subject_id"]].append(w)
    out = []
    for _, ws in sorted(by.items()):
        for w in sorted(ws, key=lambda w: seeded_key(ctx.key, "repair", w["state_id"])):
            d = donor(w)
            if d is not None:
                out.append({**w, "donor": {y: sid[(d, y)] for y in (w["year"], w["T_w"])}})
                break
    return plans.first_subjects(out, limit)


def repair(ctx, e, hosts_):
    """Repair via a cut-derived donor component or a donor time difference, each with a norm-matched control."""
    from src.interventions import capture
    r = e.repair
    layers = list(load_sites(r.sites)["band"])
    rm = Removal(ctx, "cut")
    by_id = {w["state_id"]: w for w in hosts_}

    def unit(w):
        labels = {"gold": w["gold"], "wp": w["w"]}
        return Unit(id=w["state_id"], subject=w["subject_id"], prompt=ctx.q.ids(w["state_id"]), labels=labels,
                    candidates=dict(zip(labels.values(), ctx.q.conts(w["state_id"], list(labels.values())))),
                    columns={"history": w["history_id"], "time": w["year"], "time_w": w["T_w"], "form": e.form,
                             "host_kind": "wrong_period"})

    def arms(u):
        w = by_id[u.id]
        dT, dW = w["donor"][w["year"]], w["donor"][w["T_w"]]
        if r.route == "component":
            v, pos, cut = rm.component(dT, {w["year"]}, layers), ctx.q.R(u.id), rm.edits(u.id, ())
        else:
            P = write_span(ctx.q, dT)
            v, pos, cut = (capture(ctx.model, [ctx.q.ids(dT)], P, layers=layers)[:, 0]
                           - capture(ctx.model, [ctx.q.ids(dW)], P, layers=layers)[:, 0]), write_span(ctx.q, u.id), None
        out = []
        for i, l in enumerate(layers):
            a = add(f"{r.route}@{l}", {l: v[i]}, pos, source=r.route, source_unit=dT, source_time=w["year"], layer=str(l))
            if cut is not None:
                a = compose(a.name, Arm("cut", op="cut", build=lambda rec, m=None: cut), a)
            out += [a, matched(a, "norm", int(r.seed))]
        return out
    return [unit(w) for w in hosts_], arms


def study(cfg: DictConfig, out: Path) -> tuple[Study, Context]:
    e, ctx = cfg.study, Context(cfg)
    ctx.out = out
    read = (lambda u, tokens, done: {"done": done, "missing": "not generated"}) if e.get("score_only") else \
        (lambda u, tokens, done: ctx.q.read(u.data.get("sid", u.id), tokens, done, extra=u.labels.values()))
    engine = {"max_new": 0 if e.get("score_only") else ctx.max_new, "stop_text": ctx.stop_text, "batch": ctx.batch}
    if e.get("restoration") or e.get("repair"):
        units_, arms = (restoration(ctx, e, correct_pairs(ctx, e.get("limit"))) if e.get("restoration")
                        else repair(ctx, e, repair_hosts(ctx, e.repair.route, e.get("limit"))))
        return Study(e.name, lambda: units_, arms, read, COLUMNS, engine), ctx
    by_id = {}
    for kind in e.hosts:
        for w in hosts(ctx, kind, e.get("limit")):
            sid = w["state_id"]
            key = f"{sid}|{kind}" if sid in by_id else sid
            by_id[key] = (w, kind)
    correct = [w for w, kind in by_id.values() if kind == "native_correct"]
    if correct:
        states = {w["state_id"] for w in correct}
        states.update(d for w in correct for d in ctx.donors(w, w["T_w"], n=w["donor_candidates"]))
        answers = su.native_answers(ctx.q, sorted(states), max_new=ctx.max_new, batch=ctx.batch)
        ctx.verified_correct = {s for s, r in answers.items() if not r.get("missing") and r.get("identity") == ctx.row[s]["gold"]}
        by_id = {k: (w, kind) for k, (w, kind) in by_id.items()
                 if kind != "native_correct" or w["state_id"] in ctx.verified_correct}
    ctx.anchors = defaultdict(set)
    for w, k in by_id.values():
        if k in ("wrong_period_known", "matched_correct"):
            ctx.anchors[w["history_id"]].add(w["year"])
    rec, need = {}, ctx.needed([w for w, _ in by_id.values()])
    if e.get("mismatch"):
        for key, (w, k) in by_id.items():
            years = scan_years(ctx.gold[w["history_id"]], w, "edges", e.written.edges)
            r = mismatch_of(ctx, w, by_id.values(), years)
            if r is not None:
                rec[f"{key}|mismatch"] = (w, k, r)
                need += [r["state_id"]] + [d for y in years for d in ctx.donors(r, y)]
    ctx.capture(need)

    def units():
        out = []
        for key, (w, k) in by_id.items():
            u = unit_of(ctx, e, w, k)
            if key != u.id:
                u.data["sid"], u.id = u.id, key
            out.append(u)
            if f"{key}|mismatch" in rec:
                out.append(mismatch_unit(ctx, u, rec[f"{key}|mismatch"][2]))
        return out
    arms = lambda u: arms_of(ctx, e, *rec[u.id]) if u.id in rec else arms_of(ctx, e, *by_id[u.id])
    return Study(e.name, units, arms, read, COLUMNS, engine), ctx


def run(cfg: DictConfig, out: Path) -> None:
    st, ctx = study(cfg, out)
    run_study(ctx.model, st, out, run_info(cfg))


STAGES = {"run": run, "estimate": partial(estimate, module=sys.modules[__name__])}
