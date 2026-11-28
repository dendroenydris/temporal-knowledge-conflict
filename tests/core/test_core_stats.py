import numpy as np
import pandas as pd
import pytest

from src.core import table
from src.core.stats import Estimand, estimate, select


def rows():
    recs = []
    for s in range(6):
        for k in range(2):
            u = f"s{s}:{k}"
            lab = {"gold": "G", "wp": "W"}
            recs.append(dict(study="t", model="m", unit=u, subject=f"s{s}", arm="native", role="native", identity="W", labels=lab))
            recs.append(dict(study="t", model="m", unit=u, subject=f"s{s}", arm="PD", role="treatment", identity="G" if s % 2 else "W", labels=lab, layer="1"))
            for seed in (1, 2):
                recs.append(dict(study="t", model="m", unit=u, subject=f"s{s}", arm=f"PD~in_frame{seed}", role="control", control_of="PD",
                                 control_kind="in_frame", seed=seed, identity="G" if seed == 1 and s == 0 else "W", labels=lab, layer="1"))
    recs.append(dict(study="t", model="m", unit="x", subject="s9", arm="PD", role="treatment", identity="G", labels={"gold": "G"}, missing="collision"))
    table.check(recs, "rows")
    return pd.DataFrame(recs).astype(object).where(lambda d: d.notna(), None)


def test_mean_difference_and_seed_average():
    r = rows()
    est, units = estimate(r, None, [Estimand("a", "hit:gold", arm="PD"),
                                    Estimand("d", {"hit": "gold"}, "difference", arm="PD", against="control:in_frame"),
                                    Estimand("n", "hit:gold", "difference", arm="PD", against="native", by=("layer",))], B=200, seed=1)
    a, d, n = est
    assert a["estimate"] == pytest.approx(0.5) and a["n_units"] == 6 and a["n_missing"] == 1
    # subject 0: control seeds average to .5 on both rows; PD is 0 there
    assert d["estimate"] == pytest.approx((3 - 0.5) / 6)
    assert n["by"] == {"layer": "1"} and n["estimate"] == pytest.approx(0.5)
    assert {u["unit"] for u in units if u["estimand"] == "d"} == {f"s{i}" for i in range(6)}
    assert a["lo"] <= a["estimate"] <= a["hi"]


def test_did_and_select():
    r = rows()
    assert len(select(r, {"arm": "PD", "layer": "1"})) == 12
    (e,), _ = estimate(r, None, [Estimand("did", ["hit:gold", "hit:wp"], "did", arm="PD", against="native")], B=100)
    # (gold: .5 - 0) - (wp: .5 - 1)
    assert e["estimate"] == pytest.approx(1.0)


def test_weighted_auroc_weights_rows_by_their_unit():
    recs = [dict(study="t", model="m", unit=f"u{i}", subject=f"s{i // 2}", arm="native", role="native", labels={},
                 y=float(i % 2), x=10.0 * (i % 2) + 0.1 * i) for i in range(20)]
    est, _ = estimate(pd.DataFrame(recs), None, [Estimand("auc", {"column": "y"}, "weighted_auroc", covariate={"column": "x"})], B=50)
    assert est[0]["estimate"] == pytest.approx(1.0) and est[0]["n_units"] == 10


def test_table_check_rejects_unknown_and_wrong_types():
    with pytest.raises(ValueError):
        table.check([dict(study="t", model="m", unit="u", subject="s", arm="a", role="native", nope=1)], "rows")
    with pytest.raises(ValueError):
        table.check([dict(study="t", model="m", unit="u", subject="s", arm="a", role="native", seed="x")], "rows")


def test_rows_of_several_models_and_forms_keep_their_units_apart():
    one = rows()
    two = one.assign(model="m2", identity=one["identity"].map(lambda x: "W"))
    both = pd.concat([one.assign(form="f1"), two.assign(form="f2")], ignore_index=True)
    est, _ = estimate(both, None, [Estimand("a", "hit:gold", arm="PD", by=("model", "form")),
                                   Estimand("d", "hit:gold", "difference", arm="PD", against="native", by=("model",))], B=50)
    cells = {(e["estimand"], tuple(e["by"].values())): e["estimate"] for e in est}
    assert cells[("a", ("m", "f1"))] == pytest.approx(0.5) and cells[("a", ("m2", "f2"))] == 0.0
    assert cells[("d", ("m",))] == pytest.approx(0.5) and cells[("d", ("m2",))] == 0.0


def test_choice_and_invalid_outcomes_and_unit_level_statistics():
    from src.core.outcomes import compute
    lab = {"A": "P1", "B": "P2"}
    recs = [dict(row=i, study="t", model="m", unit=f"u{i}", subject=s, block=b, arm=a, role="treatment", identity=ident,
                 labels=lab, missing=None, val=v, den=d)
            for i, (s, b, a, ident, v, d) in enumerate([("s0", 1, "A", "P1", 2.0, 1.0), ("s1", 1, "A", None, 4.0, 2.0),
                                                       ("s0", 1, "B", "P9", 1.0, 1.0), ("s1", 1, "B", "P2", 2.0, 2.0),
                                                       ("c0", 2, "C", "P1", 0.5, 1.0), ("c1", 2, "C", "P1", 1.5, 1.0)])]
    scores = pd.DataFrame([dict(row=0, kind="full", candidate="P1", roles="A", value=-1.0),
                           dict(row=0, kind="full", candidate="P2", roles="B", value=-3.0),
                           dict(row=1, kind="full", candidate="P1", roles="A", value=-2.0),
                           dict(row=1, kind="full", candidate="P2", roles="B", value=-2.0)])
    df = pd.DataFrame(recs).astype(object).where(lambda d: d.notna(), None)
    assert compute(df.iloc[:2], scores, "choice_hit:A").tolist() == [1.0, 0.0]
    assert compute(df.iloc[:2], scores, {"choice_hit": {"role": "A", "tie": 0.5}}).tolist() == [1.0, 0.5]
    assert np.isnan(compute(df.iloc[2:3], scores, "choice_hit:A").iloc[0])            # not scored
    assert compute(df.iloc[:4], scores, "is_invalid").tolist() == [0.0, 1.0, 0.0, 0.0]
    est, units = estimate(df, scores, [
        Estimand("ud", "column:val", "unit_difference", arm="A", against="B"),                 # units differ, subjects pair
        Estimand("tg", "column:val", "two_group_difference", arm="A", against="C"),
        Estimand("rt", "column:val", "ratio", arm="A", denominator={"value": "column:den"}),
        Estimand("ct", "is_invalid", "count", arm="A"),
        Estimand("dd", "column:val", "unit_difference", arm=["A", "B"], against=["C", "C"], unit="block")], B=50, seed=1)
    e = {x["estimand"]: x for x in est}
    assert e["ud"]["estimate"] == pytest.approx(1.5) and e["ud"]["n_units"] == 2
    assert e["tg"]["estimate"] == pytest.approx(2.0) and e["tg"]["n_units"] == 4
    assert e["rt"]["estimate"] == pytest.approx(2.0) and e["ct"]["estimate"] == 1.0
    assert e["dd"]["n_units"] == 0           # blocks 1 and 2 share no unit: no paired value


def test_ratio_of_unit_sums_with_its_own_denominator():
    recs = []
    for s in range(5):
        for b in (0, 1):
            base = dict(study="t", model="m", unit=f"s{s}:{b}", subject=f"s{s}", labels={})
            recs += [dict(base, arm="native", role="native", v=1.0), dict(base, arm="time", role="treatment", v=1.0 + 2 * (s + 1)),
                     dict(base, arm="cell", role="treatment", cell="S", v=1.0 + (s + 1) * (1 + b))]
    r = pd.DataFrame(recs)
    (e,), units = estimate(r, None, [Estimand("r", {"column": "v"}, "ratio", arm={"arm": "cell"}, against="native",
                                              denominator={"arm": "time"}, by=("cell",))], B=200)
    # per subject: num mean over directions 1.5 (s + 1), den 2 (s + 1)
    assert e["estimate"] == pytest.approx(0.75) and e["n_units"] == 5 and e["by"] == {"cell": "S"}
    assert e["lo"] == pytest.approx(0.75) and {u["den"] for u in units} == {2.0 * k for k in range(1, 6)}
