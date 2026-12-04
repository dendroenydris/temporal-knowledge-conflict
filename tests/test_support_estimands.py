import pandas as pd
from omegaconf import OmegaConf

from src.core.stats import estimate
from src.reanalysis.conflict_share import conflict_states
from src.reanalysis.support import lift_frames
from src.reanalysis.tables import config


def test_binding_ratio_uses_available_subjects_in_both_bins():
    rows = pd.DataFrame([
        dict(model="m", form="year_last", subject=s, history=s, identity="A", arm="native", distance=d, lift=x,
             primary_singleton=valid, eligible=True, correct=True, wrong_period=False, known=True)
        for s, d, x, valid in [("s1", 0, 4, True), ("s2", 0, 8, True), ("s2", 1, 3, True),
                              ("s3", 1, 9, True), ("s4", 1, 99, False)]
    ])
    frame, _ = lift_frames(rows, max_distance=2, witness_form="year_last")
    spec = OmegaConf.load("configs/study/reanalysis/support.yaml")
    estimates, _ = estimate(frame, None, config(spec.holder_estimands), B=200)
    ratios = [r for r in estimates if r["estimand"] == "relative_lifts/binding_ratio"]
    assert [r["estimate"] for r in ratios] == [1, 1]
    assert [r["n_units"] for r in ratios] == [2, 3]
    assert any(r["lo"] < 1 < r["hi"] for r in ratios)


def trial(time, *, form="year_first", **kwargs):
    return dict(dict(model="m", study="answers", state_kind="annual", subject="s", history="h", time=time,
                     unit=f"{time}:{form}", form=form, role="native", arm="native", relation="asked", category="correct",
                     identities=["B"], labels={"applicable": ["B"]}, primary_applicable=["A"],
                     presentation_class="wrong_period", endorsed=["B"], missing=None, text="name"), **kwargs)


def test_primary_conflict_uses_endorsement_and_the_same_question():
    rows = pd.DataFrame([
        trial(2001), trial(2001, form="year_last", endorsed=["A"], presentation_class="correct"),
        trial(2002, endorsed=["A"], presentation_class="correct"),
        trial(2003, primary_applicable=[]),
        trial(2004, state_kind="planning"), trial(2005, excluded=True),
    ])
    (result,) = conflict_states(rows, ["year_first", "year_last"]).to_dict("records")
    assert (result["time"], result["elicited"], result["known"], result["recovered"]) == (2001, True, True, None)
    assert conflict_states(rows, ["year_first", "year_last"], tier="labeled").empty


def test_support_uses_years_far_from_the_tenure_and_the_query():
    from src.reanalysis.value_support import SupportFit

    states = {("h", "P1"): {y: {"scores": {"A": float(y)}} for y in range(2039, 2056)}}
    fit = SupportFit(states, {"h": {"A": {2045}}}, {"h": "s"})
    residuals = fit._per_holder["h", "P1", "A"]
    expected = [v for y, _, v in residuals if y in (2039, 2040, 2041, 2049)]
    assert fit.time_independent_support(("h", "P1", "A"), 2055, 5) == sum(expected) / 4
    assert fit.time_independent_support(("h", "P1", "A"), 2055, 5, far=8) is None


def test_saved_applicability_preserves_empty_sets_and_reads_legacy_gold():
    from src.core.known import saved_answer
    from src.core.known import applicability

    row = {"labels": {"gold": "Q1"}}
    for fields, expected in [({}, ["Q1"]), ({"applicable": []}, []),
                             ({"applicable": ["Q1"], "primary_applicable": []}, [])]:
        assert applicability(row | fields, "primary") == saved_answer(row | fields)["G"] == expected


def test_bystander_halves_follow_reference_year_scores():
    from src.reanalysis.value_support import LiftPanel

    years = {2000: {"scores": dict(A=0, B=1, C=3, D=5)}, 2010: {"scores": dict(A=10, B=7, C=3, D=2)}}
    tenures = {"A": {2010}, "B": {1980}, "C": {1981}, "D": {1982}}
    for selection, expected in (("all", 9), ("hi", 11.5), ("lo", 4)):
        panel = LiftPanel(years, tenures, far=4, window=5, bystanders=selection)
        assert panel.lift("A", 2010) == expected
        assert panel.lift("A", 2010, score_ref={2000: {"A": 0, "B": 1}}) == 4
