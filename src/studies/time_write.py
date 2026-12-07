"""Write time into question states and measure which holder the model names."""
from __future__ import annotations

import sys
import unicodedata
from collections import defaultdict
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
from src.studies.time_helpers import (WINDOW_ARM, WINDOW_COLUMNS, YEAR_HI, YEAR_LO, boundary, reference_geometry,
                                     tenure, tenure_rank, tenures, window_host_maps, written_years,
                                     wrong_period_target, year_clamp, year_mean)
from src.study import plans, units as su
from src.study.arms import Arm, add, compose, interchange
from src.study.runner import Study, Unit, estimate, run_info, run_study
from src.study.sites import load_sites
from src.study.units import k_folds
from src.utils.formats import read_jsonl, write_jsonl
from src.utils.hashing import seeded_int, seeded_key

COLUMNS = {**WINDOW_COLUMNS, "donor": str, "own_time": bool, "target": str, "source_offset": int, "pair": str,
           "anchors": list, "foreign": list, "valid_ids": list, "same_form_witness": bool, "year_drift": float}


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

def _per_host(rows, values) -> pd.Series:
    """values(host, hosts) -> [value, ...] (one per reference row) placed on the host's first window rows."""
    hs, out = window_host_maps(rows), pd.Series(np.nan, index=rows.index)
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
        if (not WINDOW_ARM.fullmatch(str(arm)) or y is None or int(y) == asked or int(y) in (anchors or ())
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

    hs = {k: dict(h, unit=k[1], foreign=list(units[k].iloc[0].get("foreign") or [])) for k, h in window_host_maps(rows).items()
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
        C, D, rel = _features(r, scores, window_host_maps(rows[rows["model"] == m]), features)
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

    def __init__(self, cfg: DictConfig, *, frames=None, template=None, answers=None, questions=None):
        from src.models import load_model

        e = self.e = cfg.study
        self.model = load_model(cfg.model) if frames is None else frames.model
        self.model_name = cfg.model.name
        self.frames = frames = frames or su.FramesRun(e.inputs.frames_run, self.model)
        template = template or su.DATED_TEMPLATES[e.get("form", frames.form)]
        self.answers = answers or su.final_dated_answers(e.inputs.get("final_answers") or frames.labels, self.model_name)
        self.archive = self.answers[template]
        self.key, self.sites = frames.key, frames.sites
        self.q = questions or (frames.questions if template == "P1" else su.Questions(
            self.model, frames.materials, template=template, read="after_subject", name_caches=frames.caches))
        self.form, self.fold, self.inner = su.DATED_FORMS[template], frames.fold, frames.inner
        if e.get("target_rule") not in (None, "incumbent"):
            raise ValueError("time writes require the incumbent planning labels of the frames run")
        support = e.inputs.get("support") or Path(cfg.paths.data_dir) / "support/wikidata_layer1_1990_2024.v3.jsonl"
        root = Path(cfg.paths.data_dir) if cfg.get("paths") else Path(support).parent
        caches = e.inputs.get("conflict_names") or [root / "metadata/names/conflict.json", *frames.caches]
        self.final_read = su.FinalReadout(support, list(caches))
        t = frames.known.table
        self.subject = dict(zip(t["history"], t["subject"]))
        self.relation = dict(zip(t["history"], t["relation_pid"]))
        self.gold, self.cor, self.correct_at = defaultdict(dict), defaultdict(dict), defaultdict(list)
        self.row = {r.id: {"state_id": r.id, "history_id": r.history, "subject_id": r.subject, "year": int(r.time),
                           "fold": self.fold[r.subject], "inner": self.inner[r.subject], "gold": r.holder, "w": r.answer,
                           "relation": r.relation} for r in t.itertuples() if r.id in self.q.rows}
        self.final_correct = set()
        for sid, r in self.row.items():
            self.gold[r["history_id"]][r["year"]] = r["gold"]
            a = self.archive.get(sid)
            if (a and su.final_correct(a) and all(a[k] == r[k] for k in ("year", "subject_id", "history_id"))
                    and (not a["prompt"] or a["prompt"] == self.q.answer.question(self.q.rows[sid]["text"]))
                    and a["valid_ids"][0] in self.q.canon):
                self.final_correct.add(sid)
                self.cor[r["history_id"]][r["year"]] = a["valid_ids"][0]
                self.correct_at[r["year"]].append(sid)
                r.update(gold=a["valid_ids"][0], w=a["native_ids"][0], relation="asked")
        self.roster, self.replay = [], {}
        self.max_new, self.stop_text, self.batch = self.model.new_tokens(int(e.get("max_new", 64))), self.q.stop_text, int(e.get("batch", 64))
        self._states, self.gain_data = None, {}
        self._wrong_rows, self._donor_orders = None, {}

    def read(self, sid, tokens, done):
        return self.final_read(self.q, self.archive, sid, tokens, done)

    def replay_of(self, ids):
        self.replay.update(su.replay_answers(self.q, set(ids) - self.replay.keys(), self.read,
                                             max_new=self.max_new, batch=self.batch))
        return self.replay

    def correct_replay(self, sid):
        return su.replay_matches(self.replay[sid], "correct", self.archive[sid]["valid_ids"])

    def qualified(self, states):
        self.replay_of(states)
        return [s for s in states if self.correct_replay(s)]

    def nearest(self, h, T, keep):
        ys = [y for y, g in self.gold[h].items() if y != T and keep(g, y)]
        return min(ys, key=lambda y: (abs(y - T), y)) if ys else None

    def wrong_period(self) -> list[dict]:
        """Decidable wrong-period states and their prompt, retaining pooled and same-form witnesses."""
        if self._wrong_rows is not None:
            return self._wrong_rows
        coverage = self.e.get("coverage")
        banks = self.answers if coverage else {self.q.template: self.archive}
        wrong, witnesses = defaultdict(dict), defaultdict(set)
        for template, bank in banks.items():
            for sid, r in bank.items():
                if r["missing"]:
                    continue
                if r["category"] == "wrong_period" and r["valid_ids"]:
                    wrong[sid][template] = r
                elif r["category"] == "correct":
                    for g in set(r["native_ids"]) & set(r["valid_ids"]):
                        witnesses[r["history_id"], template, g].add(r["year"])
        rows = []
        for sid, forms in sorted(wrong.items()):
            template = next(t for t in su.DATED_FORMS if t in forms)
            if template != self.q.template:
                continue
            r = forms[template]
            if any(a["valid_ids"] != r["valid_ids"] for a in forms.values()):
                raise ValueError(f"applicability differs by form: {sid}")
            witness = {t: any(witnesses[r["history_id"], t, g] - {r["year"]} for g in r["valid_ids"]) for t in banks}
            base = self.row.get(sid)
            stratum = "known" if any(witness.values()) else "not_elicited"
            w = r["native_ids"][0] if len(r["native_ids"]) == 1 else None
            reason = ("missing planning prompt" if base is None else
                      "no compatible single incumbent" if [base["gold"]] != r["valid_ids"] else
                      "no single wrong holder in inventory" if w not in self.q.canon else
                      "archived prompt differs" if r["prompt"] and r["prompt"] != self.q.answer.question(self.q.rows[sid]["text"]) else None)
            other_form = next((bank[sid] for t, bank in self.answers.items() if t != template and sid in bank), {})
            elicited = (other_form.get("category") == "correct" and not other_form.get("missing")
                        and bool(set(other_form.get("native_ids", ())) & set(r["valid_ids"])))
            roster = {**r, "form": self.form, "stratum": stratum, "same_form_witness": witness[template], "elicited": elicited,
                      "wrong_period_forms": [su.DATED_FORMS[t] for t in forms], "reason": reason}
            self.roster.append(roster)
            if reason:
                continue
            h = r["history_id"]
            rows.append({**base, **roster, **wrong_period_target(self.gold[h], self.cor[h], r["year"], base["gold"], w),
                         "stratum": stratum, "w": w, "relation": "other_holder"})
        self._wrong_rows = rows
        return rows

    def correct(self) -> list[dict]:
        """Final-resolver correct states with the nearest correct alternative state."""
        out = []
        for sid in sorted(self.final_correct):
            r = self.row[sid]
            h, T = r["history_id"], r["year"]
            near = [y for y, g in self.cor[h].items() if g != r["gold"]]
            Tw = min(near, key=lambda y: (abs(y - T), y), default=None)
            out.append({**r, "T_w": Tw, "gold_Tw": self.cor[h].get(Tw)})
        return out

    def donor_order(self, w, y, *, order_key=None):
        """Aligned other-subject prompts in the same outer and a different inner fold."""
        key = w["state_id"], y, order_key
        if key in self._donor_orders:
            return self._donor_orders[key]
        cand = [x for x in self.correct_at.get(y, ()) if self.row[x]["fold"] == w["fold"]
                and self.row[x]["inner"] != w["inner"] and self.row[x]["subject_id"] != w["subject_id"]
                and self.q.aligned(w["state_id"], x)]
        order_key = self.key if order_key is None else order_key
        answer = sorted(cand, key=lambda x: seeded_key(order_key, "W2", w["state_id"], x))
        self._donor_orders[key] = answer
        return answer

    def qualified_donors(self, orders, n):
        """Try the next aligned candidate for each write in a single native batch."""
        active = [(i, iter(order), n) for i, order in enumerate(orders) if order and n]
        while active:
            picks = [(i, sid, order, need) for i, order, need in active if (sid := next(order, None)) is not None]
            self.replay_of(sid for _, sid, _, _ in picks)
            active = []
            for i, sid, order, need in picks:
                if self.correct_replay(sid):
                    yield i, sid
                    need -= 1
                if need:
                    active.append((i, order, need))

    def donors(self, w, y, n=2):
        if w.get("donor_candidates") is not None:
            n = min(n, int(w["donor_candidates"]))
        return [s for _, s in self.qualified_donors([self.donor_order(w, y)], n)]

    def positive_controls(self, limit):
        by, by_history = defaultdict(list), defaultdict(list)
        for sid in self.final_correct:
            by_history[self.row[sid]["history_id"]].append(sid)
        for w in self.correct():
            sid = w["state_id"]
            options = [d for d in by_history[w["history_id"]] if self.row[d]["history_id"] == w["history_id"]
                       and self.row[d]["gold"] != w["gold"] and self.q.aligned(sid, d)]
            if options:
                options.sort(key=lambda d: (abs(self.row[d]["year"] - w["year"]), self.row[d]["year"], d))
                g = self.row[options[0]]["gold"]
                order = [d for d in options if self.row[d]["gold"] == g]
                by[w["subject_id"]].append({**w, "gold_Tw": g, "positive_order": order, "stratum": "positive_control"})
        key = lambda w: seeded_key(self.key, "year-first-control", w["state_id"])
        return sorted((min(rs, key=key) for rs in by.values()), key=key)[:limit]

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

    def prototype_rows(self, w, y):
        return self.qualified(self.donor_order(w, y))

    def prototype(self, l, w, y):
        """Mean at year y from at least three eligible independent donor subjects."""
        xs = self.prototype_rows(w, y)
        if len({self.row[x]["subject_id"] for x in xs}) < 3:
            return None
        return torch.stack([self.state(l, x) for x in xs]).mean(0)

    def needed(self, hosts) -> list:
        """Capture exactly the prompts whose states are read by the specified writes."""
        out = {w["state_id"] for w, _ in hosts}
        requests, prototypes = {}, set()
        for w, kind in hosts:
            for rule, spec in self.e.written.items():
                if kind not in spec.get("hosts", self.e.hosts):
                    continue
                if rule == "positive_cross_year":
                    out.update(w["positive_order"][:1])
                elif rule in ("window", "edges"):
                    for y in scan_years(self.gold[w["history_id"]], w, rule, spec):
                        requests[w["state_id"], y] = self.donor_order(w, y)
                elif rule in ("contrast", "mid_complement"):
                    y = w["T_w"] if rule == "contrast" else written_year(self, w, "mid", "own")
                    prototypes.update(self.donor_order(w, w["year"]))
                    prototypes.update(self.donor_order(w, y))
                elif rule == "gain":
                    out.update(r["state_id"] for r in w.get("reference", ()))
                else:
                    for target in spec.get("targets", ("own", "other") if kind == "mirror" else ("own",)):
                        y = written_year(self, w, rule, target)
                        requests[w["state_id"], y] = self.donor_order(w, y)
        out.update(self.qualified(prototypes))
        out.update(s for _, s in self.qualified_donors(requests.values(), 2))
        return sorted(out)


def hosts(ctx, kind: str, limit) -> list[dict]:
    """Select a wrong-period or native-correct host panel, retaining the wrong-period references of matched hosts."""
    def one_per_subject(rs, tag):
        by = defaultdict(list)
        for r in rs:
            by[r["subject_id"]].append(r)
        return [min(v, key=lambda r: seeded_key(ctx.key, tag, r["state_id"])) for _, v in sorted(by.items())]
    if kind == "positive_control":
        rows = ctx.positive_controls(int(ctx.e.coverage.positive_controls))
    elif kind == "mirror":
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
        rows = [w for w in ctx.wrong_period() if w["stratum"] == stratum
                and (ctx.e.get("coverage") or w["T_w"] is not None)]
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
    if rule == "positive_cross_year":
        return ctx.row[w["positive_order"][0]]["year"] if w["positive_order"] else None
    if rule == "same_time":
        return T
    if rule == "wrong_period_time":
        return Tw
    if rule == "beyond":
        return beyond_year(G, w, set(ctx.cor[w["history_id"]].values()))[0]
    if rule in ("mid", "far"):
        wy = written_years(G, w["gold"], T, Tw) if target == "own" else written_years(G, w["gold_Tw"], Tw, T)
        return None if wy is None else wy[rule]
    if Tw is None:
        return None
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
    ds = w["positive_order"][:1] if rule == "positive_cross_year" else ctx.donors(w, y)
    for slot, donor in zip(slots, ds):
        name = f"{rule}@{site}" + (f"/{target}" if target != "own" else "")
        out.append(interchange(name, B, {l: ctx.state(l, donor) for l in B}, positions, **cols, source="donor",
                               source_unit=slot, source_time=y, target=target, source_offset=y - w["year"],
                               donor=donor, **({"own_time": True} if rule == "same_time" and target == "own" and slot == "a" else {})))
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
            if rule == "gain":
                from src.studies.time_gain import gain_arms
                u = unit_of(ctx, e, w, kind)
                u.data = {**w, "sources": {}}
                specs = [{"arm": f"{f}:{site}:{spec.alpha}", "family": f, "site": site,
                          "alpha": float(spec.alpha)} for f in ("Own", "Rand")]
                if ctx.gain_data.get((u.id, site)):
                    out += list(gain_arms(u, ctx.gain_data, ctx.q, specs))
                    continue
                writes = []
            elif rule == "contrast":
                writes = contrast_arms(ctx, w, site, positions)
                if ctx.e.get("coverage"):
                    writes = [a for a in writes if a.columns.get("own_time")]
            elif rule == "mid_complement":
                writes = complement_arms(ctx, w, site, positions)
            else:
                slots = list(own.get("slots", spec.slots))
                writes = [a for t in spec.get("targets", targets) for a in donor_arms(ctx, w, rule, site, t, slots, positions)]
            if not writes:
                reason = "missing frame" if ctx.frame(site, w["fold"])[1] is None else (
                    "no compatible replayed prototype" if rule in ("contrast", "mid_complement", "gain")
                    else "no aligned correct replayed donor")
                out.append(Arm(f"{rule}@{site}", build=lambda rec, m, reason=reason: reason,
                               columns={"op": rule, "missing": reason}))
            for a in writes:
                out.append(a)
                for k, seeds in spec.controls.items():
                    out += [matched(a, k, s, name=f"{a.name}~{k}" + (f"/{s}" if len(seeds) > 1 else "")) for s in seeds]
    return out


def unit_of(ctx, e, w, kind) -> Unit:
    sid = w["state_id"]
    correct = kind in ("mirror", "native_correct")
    positive = kind == "positive_control"
    other = w["gold_Tw"] if correct or positive else w["w"]
    labels = {"gold": w["gold"], ("alternate" if positive else "corr" if correct else "wp"): other}
    if "beyond" in e.written and not correct:
        h3 = beyond_year(ctx.gold[w["history_id"]], w, set(ctx.cor[w["history_id"]].values()))
        labels["h3"] = h3[1] if h3[0] is not None else None
    labels = {k: v for k, v in labels.items() if v}
    qids = list(dict.fromkeys(labels.values()))
    cols = {"history": w["history_id"], "fold": w["fold"], "time": w["year"], "form": ctx.form, "stratum": kind,
            "host_kind": kind, "time_w": w.get("T_w"), "state_id": sid,
            **{k: w.get(k) for k in ("valid_ids", "same_form_witness")}}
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
    ctx.replay_of(ctx.final_correct)
    for h, values in sorted(ctx.cor.items()):
        by = {y: g for y, g in values.items() if ctx.correct_replay(sid[h, y])}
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

    ctx.replay_of(ctx.final_correct)

    def donor(w):
        T, Tw, own = w["year"], w["T_w"], ctx.q.holders(w["state_id"])
        cands = []
        for h, by in ctx.cor.items():
            g = by.get(T)
            if (g is None or by.get(Tw) != g or ctx.subject[h] == w["subject_id"] or ctx.relation[h] != ctx.relation[w["history_id"]]
                    or g in own or any(ctx.gold[h].get(y) != g for y in range(min(T, Tw), max(T, Tw) + 1))):
                continue
            if all(ctx.correct_replay(sid[h, y]) and lined(w["state_id"], sid[h, y]) for y in (T, Tw)):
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



def in_subject_shard(subject, shard):
    count, index = int(shard.count), int(shard.index)
    if not 0 <= index < count:
        raise ValueError(f"invalid subject shard {index}/{count}")
    return seeded_int("subject-shard", subject, digits=16) % count == index


def study(cfg: DictConfig, out: Path, *, context=None) -> tuple[Study, Context]:
    e, ctx = cfg.study, context or Context(cfg)
    ctx.out = out
    read = (lambda u, tokens, done: {"done": done, "missing": "not generated"}) if e.get("score_only") else \
        (lambda u, tokens, done: ctx.read(u.data.get("sid", u.id), tokens, done))
    engine = {"max_new": 0 if e.get("score_only") else ctx.max_new, "stop_text": ctx.stop_text, "batch": ctx.batch, "prefix": 0}
    if e.get("restoration") or e.get("repair"):
        units_, arms = (restoration(ctx, e, correct_pairs(ctx, e.get("limit"))) if e.get("restoration")
                        else repair(ctx, e, repair_hosts(ctx, e.repair.route, e.get("limit"))))
        return Study(e.name, lambda: units_, arms, read, COLUMNS, engine), ctx
    coverage, by_id = e.get("coverage"), {}
    kinds = list(e.hosts) + (["positive_control"] if coverage and ctx.form == "year_first"
                             and coverage.positive_controls else [])
    if selection := e.inputs.get("hosts"):
        for r in read_jsonl(Path(selection))[:e.get("limit")]:
            sid = r["state_id"]
            if sid in ctx.final_correct:
                by_id[sid] = (ctx.row[sid], "matched_correct")
    else:
        for kind in kinds:
            for w in hosts(ctx, kind, e.get("limit")):
                if coverage and not in_subject_shard(w["subject_id"], coverage.shard):
                    continue
                sid = w["state_id"]
                key = f"{sid}|{kind}" if sid in by_id else sid
                by_id[key] = (w, kind)
    ctx.replay_of(w["state_id"] for w, _ in by_id.values())
    ctx.replay_of(d for w, k in by_id.values() if k == "positive_control" for d in w["positive_order"])
    failed, rejected = {}, {}
    for key, (w, kind) in by_id.items():
        sid = w["state_id"]
        live = ctx.replay[sid]
        if kind == "positive_control":
            w["positive_order"] = [s for s in w["positive_order"] if ctx.correct_replay(s)]
        wp = kind in ("wrong_period_known", "not_elicited", "not_elicited_one")
        expected = [w["w"]] if wp else [w["gold"]]
        category = "wrong_period" if wp else "correct"
        if not su.replay_matches(live, category, expected):
            failed[key] = "host replay differs from archived answer"
            if wp:
                rejected[sid] = failed[key]
        elif kind == "positive_control" and not w["positive_order"]:
            failed[key] = "no positive control donor passed replay"
    if coverage:
        ctx.roster = [{**r, "reason": rejected.get(r["state_id"], r["reason"])} for r in ctx.roster
                      if in_subject_shard(r["subject_id"], coverage.shard)]
    by_id = {key: pair for key, pair in by_id.items() if key not in failed}
    ctx.anchors = defaultdict(set)
    for w, k in by_id.values():
        if k in ("wrong_period_known", "matched_correct"):
            ctx.anchors[w["history_id"]].add(w["year"])
    gain_hosts = defaultdict(list)
    if "gain" in e.written and e.written.gain.hosts:
        groups = defaultdict(list)
        tokens = lambda sid: tuple(ctx.q.ids(sid)[p] for p in ctx.q.R(sid))
        for sid in ctx.qualified(sorted(ctx.final_correct)):
            groups[tokens(sid)].append(ctx.row[sid])
        for w, kind in by_id.values():
            if kind in e.written.gain.hosts:
                tok = tokens(w["state_id"])
                w.update(reference=groups[tok], sources={})
                if groups[tok]:
                    gain_hosts[tok].append(w)
    rec, need = {}, ctx.needed(list(by_id.values()))
    if e.get("mismatch"):
        for key, (w, k) in by_id.items():
            years = scan_years(ctx.gold[w["history_id"]], w, "edges", e.written.edges)
            r = mismatch_of(ctx, w, by_id.values(), years)
            if r is not None:
                rec[f"{key}|mismatch"] = (w, k, r)
                need += [r["state_id"]] + [d for y in years for d in ctx.donors(r, y)]
    if need:
        ctx.capture(need)
    if gain_hosts:
        from src.studies.time_gain import project
        sites = {s: ctx.sites[s] for s in e.written.gain.sites}
        for ws in gain_hosts.values():
            data, _ = project(ws, ws[0]["reference"], ctx._states, ctx.frames.bases, sites, ctx.model.device)
            ctx.gain_data.update(data)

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


def recovery_contexts(cfg):
    from src.models import load_model

    e = cfg.study
    model = load_model(cfg.model)
    frames = su.FramesRun(e.inputs.frames_run, model)
    archive = su.final_dated_answers(e.inputs.get("final_answers") or frames.labels, cfg.model.name)
    return [Context(cfg, frames=frames, template=t, answers=archive) for t in su.DATED_FORMS]


def run(cfg: DictConfig, out: Path) -> None:
    e, info = cfg.study, run_info(cfg)
    if not (coverage := e.get("coverage")):
        st, ctx = study(cfg, out)
        return run_study(ctx.model, st, out, info)
    info["shard"] = f"{coverage.shard.index}-of-{coverage.shard.count}"
    roster = []
    for ctx in recovery_contexts(cfg):
        st, _ = study(cfg, out / f"states-{ctx.form}", context=ctx)
        roster.extend({**info, **row} for row in ctx.roster)
        run_study(ctx.model, st, out, info)
    write_jsonl(out / "roster.jsonl", roster)


def recovery_outcomes(rows, scores, cfg):
    if not cfg.study.get("coverage"):
        return rows, scores
    keys = ["model", "form", "unit"]
    hit = rows["identity"] == rows["labels"].map(lambda lab: lab.get("gold"))
    controls = rows[(rows["arm"].isin(("same_time@star~dose", "same_time@band~dose"))) & rows["missing"].isna()].assign(hit=hit)
    hit_by = controls.set_index(keys + ["control_of"])["hit"]
    rows["write_only"] = [
        float(bool(h) and not hit_by.loc[key]) if not r.missing and key in hit_by.index else np.nan
        for r, h in zip(rows.itertuples(), hit) for key in [(r.model, r.form, r.unit, r.arm)]]
    return rows, scores


def AFTER(est, cfg, out):
    if not cfg.study.get("coverage"):
        return
    path = Path(cfg.study.inputs.get("rows") or out / "rows.jsonl")
    roster = read_jsonl(path.with_name("roster.jsonl"), missing_ok=True)
    by_state = defaultdict(list)
    for r in read_jsonl(path, missing_ok=True):
        by_state[r["model"], r["form"], r["state_id"]].append(r)
    count_rows = []
    for r in roster:
        arms = by_state[r["model"], r["form"], r["state_id"]]
        treatment = {a["arm"] for a in arms if a["role"] == "treatment" and a.get("own_time")}
        available = [a for a in arms if a["arm"] in treatment and a["role"] == "treatment" and not a.get("missing")]
        controls = [a for a in arms if (a.get("control_of") in treatment and a["role"] == "control"
                                        and not a.get("missing"))]
        hits = lambda xs: any(a.get("identity") in r["valid_ids"] for a in xs)
        recovered, control = hits(available), hits(controls)
        confirmed = recovered or r["elicited"]
        count_rows.append({**r, "unit": r["state_id"], "subject": r["subject_id"],
                           "available": bool(available), "recovered": recovered, "control": control,
                           "confirmed": confirmed, "upper_if_unevaluable": confirmed or not available})
    if not count_rows:
        return
    from src.core.stats import estimate as estimate_rows
    from src.utils.formats import dumps

    panel = pd.DataFrame(count_rows)
    by = ["form", "stratum"]
    specs = [{"name": "coverage_" + name, "statistic": "ratio", "value": "column:" + name,
              "arm": {}, "params": {"per_unit": "rows"}, "by": group}
             for name in ("available", "elicited", "recovered", "control", "confirmed", "upper_if_unevaluable")
             for group in ([], by)]
    results, units = estimate_rows(panel, None, specs, B=int(cfg.study.B), seed=int(cfg.study.seed), run=run_info(cfg))
    table.append(out / "estimates.jsonl", results, "estimates")
    with (out / "estimate_units.jsonl").open("a", encoding="utf-8") as handle:
        handle.writelines(dumps(unit) + "\n" for unit in units)


def estimate_stage(cfg, out):
    path = Path(cfg.study.inputs.get("rows") or out / "rows.jsonl")
    estimate(cfg, out, module=sys.modules[__name__])
    if not path.is_file() or not path.stat().st_size:
        AFTER([], cfg, out)


TRANSFORM = recovery_outcomes
STAGES = {"run": run, "estimate": estimate_stage}
