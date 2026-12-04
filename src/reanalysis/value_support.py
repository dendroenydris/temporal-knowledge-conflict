"""Year-specific and time-independent support of a holder."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

DMAX = 8      # kernel support: |d| <= DMAX; beyond is the reference level 0
FAR = 4       # years from a tenure (or a handover) treated as far
W = 5         # strict alpha and lift: reference years more than W years from the target year
N_FOLDS = 5
ALS_ITERATIONS = 30


def tenure_distance(years, t: int) -> int:
    """Signed distance from year t to a tenure: 0 inside; negative when t lies before the nearest tenure year."""
    if t in years:
        return 0
    best = min(years, key=lambda y: (abs(t - y), y))
    return t - best


def distance_band(d: int) -> str:
    """The band of a distance in years from a tenure: '1', '2-3' or '>=4' (0 falls in '2-3')."""
    return "1" if d == 1 else "2-3" if d <= 3 else ">=4"


def distance_bin(d: int) -> int | None:
    """The kernel level of a distance; None beyond DMAX (the reference level)."""
    return d if abs(d) <= DMAX else None


@dataclass
class SupportFit:
    """The additive fit S = alpha + k(d) of one model's scores, with the kernel fitted without each subject's fold."""
    states: dict
    valid: dict
    subject: dict
    holder_keys: list = field(init=False)
    bins: list = field(init=False)
    kernel: np.ndarray = field(init=False)
    fold_kernels: list = field(init=False)
    fold_of: dict = field(init=False)

    def __post_init__(self):
        obs = []
        for (h, t), ys in self.states.items():
            per = self.valid.get(h, {})
            for year, st in ys.items():
                for q, s in st["scores"].items():
                    if q not in per or not per[q] or s is None:
                        continue
                    obs.append((h, t, q, year, tenure_distance(per[q], year), s))
        self.holder_keys = sorted({(o[0], o[1], o[2]) for o in obs})
        hidx = {k: i for i, k in enumerate(self.holder_keys)}
        self.bins = [0] + [d for d in range(-DMAX, DMAX + 1) if d != 0]
        self._bidx = {b: i for i, b in enumerate(self.bins)}
        self._H = np.array([hidx[(o[0], o[1], o[2])] for o in obs], int)
        self._Bn = np.array([self._bidx.get(distance_bin(o[4]), -1) for o in obs], int)
        self.S = np.array([o[5] for o in obs], float)
        self.fold_of = {s: i % N_FOLDS for i, s in enumerate(sorted(set(self.subject.values())))}
        self.fold = np.array([self.fold_of[self.subject[o[0]]] for o in obs], int)
        self.kernel = self._fit(np.ones(len(obs), bool))
        self.fold_kernels = [self._fit(self.fold != f) for f in range(N_FOLDS)]
        Bn = self._Bn
        kern = np.where(Bn >= 0, np.stack(self.fold_kernels)[self.fold, np.maximum(Bn, 0)], 0.0)
        self._per_holder = defaultdict(list)
        for (h, form, q, year, distance, score), term in zip(obs, kern):
            self._per_holder[h, form, q].append((year, distance, score - term))

    def _fit(self, mask):
        """Alternating least squares for S = alpha_h + k(bin), k(reference) = 0."""
        H, Bn, S = self._H, self._Bn, self.S
        n_h, n_b = len(self.holder_keys), len(self.bins)
        k = np.zeros(n_b)
        for _ in range(ALS_ITERATIONS):
            resid = S - np.where(Bn >= 0, k[Bn], 0.0)
            num = np.bincount(H[mask], resid[mask], n_h)
            den = np.bincount(H[mask], minlength=n_h)
            alpha = np.where(den > 0, num / np.maximum(den, 1), 0.0)
            r2 = S - alpha[H]
            m2 = mask & (Bn >= 0)
            numk = np.bincount(Bn[m2], r2[m2], n_b)
            denk = np.bincount(Bn[m2], minlength=n_b)
            k = np.where(denk > 0, numk / np.maximum(denk, 1), 0.0)
        return k

    def bin_index(self, b) -> int:
        return self._bidx[b]

    def time_independent_support(self, key, exclude_year=None, window=0, *, far=FAR) -> float | None:
        """Mean out-of-fold residual over eligible reference years, requiring at least two."""
        vals = [r for y, d, r in self._per_holder.get(key, ())
                if abs(d) >= far and (exclude_year is None or abs(y - exclude_year) > window)]
        return float(np.mean(vals)) if len(vals) >= 2 else None

    def kernel_at(self, history, holder, year, fold) -> float:
        """The out-of-fold kernel value of a holder at a year."""
        b = self._bidx.get(distance_bin(tenure_distance(self.valid[history][holder], year)), -1)
        return float(self.fold_kernels[fold][b]) if b >= 0 else 0.0


class LiftPanel:
    """Compare scores to same-prompt bystanders in reference years."""

    def __init__(self, years: dict, holder_tenures: dict, *, far: int, window: int, bystanders="all"):
        if bystanders not in ("all", "hi", "lo"):
            raise ValueError(f"unknown bystander selection {bystanders!r}")
        self.bystanders = bystanders
        self.far, self.window = far, window
        self.dist = {q: {y: tenure_distance(holder_tenures[q], y) for y in years} for q in holder_tenures
                     if holder_tenures[q]}
        self.S = {y: {q: v for q, v in st["scores"].items() if v is not None and q in self.dist}
                  for y, st in years.items()}
        self.excluded = {y: set(st.get("G") or []) | set(st.get("endorsed") or []) for y, st in years.items()}

    def relative_level(self, q, y, scores):
        """Holder score relative to far, unendorsed bystanders at the same prompt."""
        others = [v for b, v in scores.items() if b in self.dist and b != q and b not in self.excluded[y]
                  and v is not None and abs(self.dist[b][y]) >= self.far]
        return scores[q] - np.mean(others) if others and scores.get(q) is not None else None

    def lift(self, q, T, *, score_ref=None, pair=(), score_at=None) -> float | None:
        """Average the lift across eligible reference years, sharing bystanders for paired holders."""
        terms = self.lift_terms(q, T, score_ref=score_ref, pair=pair, score_at=score_at)
        return float(np.mean([v for _, v in terms])) if terms else None

    def lift_terms(self, q, T, *, score_ref=None, pair=(), score_at=None) -> list[tuple[int, float]] | None:
        """Per-reference-year lift after subtracting bystander means in both prompts."""
        dist, far = self.dist, self.far
        ST = self.S if score_at is None else score_at
        SR = score_ref if score_ref is not None else ST
        if T not in ST or q not in ST[T]:
            return None
        vals = []
        for y in SR:
            if abs(y - T) <= self.window or q not in SR[y] or abs(dist[q][y]) < far:
                continue
            if any(p not in SR[y] or p not in ST[T] or abs(dist[p][y]) < far for p in pair):
                continue
            ex = self.excluded[T] | self.excluded[y] | {q} | set(pair)
            B = [b for b in ST[T] if b in SR[y] and b not in ex and abs(dist[b][T]) >= far and abs(dist[b][y]) >= far]
            if self.bystanders != "all" and len(B) >= 2:
                B.sort(key=SR[y].__getitem__)
                mid = len(B) // 2
                B = B[mid:] if self.bystanders == "hi" else B[:mid]
            if not B:
                continue
            vals.append((y, (ST[T][q] - np.mean([ST[T][b] for b in B])) - (SR[y][q] - np.mean([SR[y][b] for b in B]))))
        return vals


def nearest_competitor(p: LiftPanel, g, T):
    """The other scored holder whose tenure is nearest to T (outside it; the earlier on a tie), or None."""
    others = [q for q in p.S[T] if q != g and p.dist[q][T] != 0]
    return min(others, key=lambda q: (abs(p.dist[q][T]), p.dist[q][T])) if others else None


@dataclass
class FarMargin:
    """Score margin with shared-reference time-specific lifts for both holders."""
    w: str
    margin: float
    lift_g: float
    lift_w: float

    @property
    def far(self) -> float:
        return self.margin - (self.lift_g - self.lift_w)


def nearest_tenure_margin(p: LiftPanel, g, T) -> FarMargin | None:
    """Split the margin against the nearest competitor into far-year and lift terms."""
    if T not in p.S or g not in p.S[T]:
        return None
    w = nearest_competitor(p, g, T)
    if w is None:
        return None
    bg, bw = p.lift(g, T, pair=(g, w)), p.lift(w, T, pair=(g, w))
    if bg is None or bw is None:
        return None
    return FarMargin(w, p.S[T][g] - p.S[T][w], bg, bw)


def scored_holders(st: dict, tenures: dict) -> list:
    """The holders of a state with a score and a tenure in the history."""
    return [q for q in st["scores"] if q in tenures and tenures[q] and st["scores"][q] is not None]


class StatePredictors:
    """Prospective predictors using reference years away from the query."""

    def __init__(self, fit: SupportFit, *, far: int, window: int, bystanders="all"):
        self.fit, self.far, self.window = fit, far, window
        self.panels = {key: LiftPanel(ys, fit.valid.get(key[0], {}), far=far, window=window, bystanders=bystanders)
                       for key, ys in fit.states.items()}
        self._terms = {}

    def lift_terms(self, h, t, q, y):
        key = h, t, q, y
        if key not in self._terms:
            self._terms[key] = self.panels[h, t].lift_terms(q, y)
        return self._terms[key]

    def time_specific(self, h, t, g, T) -> float | None:
        """Mean lift of g over its other years, from years and reference years more than the window from T."""
        ys, window = self.fit.states[(h, t)], self.window
        vals = []
        for y in (y for y, s2 in ys.items() if s2["G"] == [g] and abs(y - T) > window):
            kept = [v for z, v in self.lift_terms(h, t, g, y) or () if abs(z - T) > window]
            if kept:
                vals.append(float(np.mean(kept)))
        return float(np.mean(vals)) if vals else None

    def gap(self, h, t, g, T, cands) -> float | None:
        """Gold strength minus its strongest rival, excluding years near each holder's tenure."""
        a = {q: self.fit.time_independent_support((h, t, q), exclude_year=T, window=self.window,
                                                  far=self.far) for q in cands}
        rivals = [a[q] for q in cands if q != g and a[q] is not None]
        return a[g] - max(rivals) if a[g] is not None and rivals else None

    def boundary_distance(self, h, st, T, others) -> float:
        hd, per = st.get("hd"), self.fit.valid[h]
        return float(hd) if hd is not None else float(min(abs(tenure_distance(per[q], T)) for q in others))
