import json
from math import isfinite
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.data.materials import build_materials
from src.data.prompts import load_templates
from src.run import run
from src.utils.formats import write_json, write_jsonl
from tests.test_materials import _bundle
from tests.tiny_model import tiny

@pytest.mark.parametrize("study, endpoint", [
    ("answers/fresh_wordings", "wording_target_hit"),
    ("answers/templama_composition", "all_prompts/wrong_period/state"),
    ("learning/matched_counts", "strength_count"),
    ("reanalysis/edge_direction", "calendar_shift"),
    ("reanalysis/exposure_order", "count_strength/suffix"),
    ("reanalysis/frozen_frame", "pooled_fraction"),
    ("reanalysis/misresolution_share", "calibrated_margin_reweighted"),
    ("reanalysis/relations", "scored_correct"),
    ("reanalysis/route_by_gap", "cell_over_time"),
    ("reanalysis/write_back", "matched/write_only"),
    *((f"time_frame/adapter_reuse{suffix}", "margin_shift") for suffix in ("", "_band")),
    ("time_route/templama_access", "access_subject_share"),
    *((f"time_route/templama_{variant}", "cube_subject_share") for variant in ("matched", "office", "position")),
    ("time_write/origin_calibration", "origin/rho"),
    ("time_write/requested_time_recovery", "coverage_available"),
])
def test_supplementary(study, endpoint, tmp_path, monkeypatch):
    origin = study.endswith("origin_calibration")
    target = "reanalysis/misresolution_share" if origin else study  # Origin only estimates through its archive consumer.
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"):
        configs = [compose(config_name="run", overrides=[f"study={name}", "model.device=cpu", f"paths.output_dir={tmp_path}"])
                   for name in dict.fromkeys((study, target))]
    cfg = configs[-1]
    e, model = cfg.study, cfg.model.name
    OmegaConf.set_struct(e, False)
    e.update(dict(out_dir=str(tmp_path / study), B=10, stages=["analyse" if target.startswith("reanalysis/") else "estimate"]))
    rows, scores = tmp_path / "rows.jsonl", tmp_path / "scores.jsonl"
    base = dict(model=model, study="answers", subject="s", history="s_P6", unit="u", time=2000, role="native", form="year_last")
    e.inputs.update({key: str(path) for key, path in (("rows", rows), ("scores", scores))
                     if key in e.inputs and (key == "rows" or e.inputs[key])})

    if study.endswith("fresh_wordings"):
        write_jsonl(rows, [dict(base, row=i, unit=side, arm="native", state="u", wording="year_during",
                               year_role=side, state_kind=kind, presentation_class="correct", wording_stratum="known",
                               endorsed=["g"], target_ids=["g"], technical=False)
                           for i, (side, kind) in enumerate((("requested", "wording"), ("placebo", "placebo")))])
    elif study.endswith("templama_composition"):
        mat = build_materials(_bundle(), reserved=set(), foil_seed_key="smoke", dictionary_tag="smoke", templates=load_templates())
        write_jsonl(tmp_path / "annual-schedule.jsonl", mat["annual-schedule.jsonl"])
        e.inputs.materials, e.sample_fraction, e.stages = [str(tmp_path)], 1, ["plan", "estimate"]
        write_jsonl(rows, [dict(base, unit=r["prompt_id"], state_id=r["state_id"], history=r["history_id"],
                               subject=r["subject_id"], time=r["year"], property=r["property_pid"], form="P0",
                               arm="native", applicable=[r["gold_id"]], identities=[r["gold_id"]], category="correct", done=True)
                           for r in mat["annual-schedule.jsonl"] if r["template_id"] == "P0"])
    elif study.endswith("matched_counts"):
        monkeypatch.setattr("src.studies.learning.language_model", lambda _: tiny())
        e.update(dict(acquisition_updates=1, subjects=4, blocks=[1], stages=["run", "estimate"]))
        e.matched.families, e.engine.max_new, e.inputs.rows = 1, 1, None
    elif study.endswith("exposure_order"):
        write_jsonl(rows, [dict(base, row=i, arm=f"arm{n}", form="valid_time", block=1, count_a=n,
                               last="A", spacing="dispersed", sequence=seq, labels={"A": "a", "B": "b", "gold": "a", "other": "b"})
                           for i, (n, seq) in enumerate(((2, "BABA"), (6, "AAAAABA")))])
        write_jsonl(scores, [dict(row=i, kind="full", candidate=c, value=v) for i in range(2) for c, v in (("a", i), ("b", 0))])
    elif study.endswith("edge_direction"):
        gold = {y: "g" if 2001 <= y <= 2003 else "w" for y in range(1999, 2006)}
        write_jsonl(rows, [dict(base, row=y, host_kind="wrong_period_known", time=2002, time_w=1999,
                               arm=f"window{y-2002:+d}@band", source_time=y, labels={"gold": "g"}, identity=h, gold_by_year=gold)
                           for y, h in gold.items()])
    elif study.endswith("frozen_frame"):
        e.inputs.readouts = str(rows)
        write_jsonl(rows, [dict(base, site="R", block=1, arm="frame", control_of=None, control_kind=None, delta=1, native_s=2)])
    elif study.startswith("time_frame/"):
        e.reuse.update({k: str(tmp_path) for k in ("frames_dir", "adapters", "pairs")})
        e.stages = ["readouts", "estimate"]
        write_jsonl(rows, [dict(base, row=i, adapter="acquisition", block=1, form="number", site="R",
                               arm=arm, role=role, layer="1,3" if study.endswith("_band") else "1", labels={"source": "w", "base": "g"})
                           for i, (arm, role) in enumerate((("native", "native"), ("source_time", "reference"), ("frame", "treatment")))])
        write_jsonl(scores, [dict(row=i, kind="full", candidate=c, value=v) for i in range(3) for c, v in (("w", i), ("g", 0))])
    elif study.startswith("time_route/") or study.endswith("route_by_gap"):
        pairs = [dict(pair=f"p{i}-{pid}", pid=pid, subject=f"s{i}", holders=[f"s{i}"], times=[2000, 2002])
                 for i in range(15) for pid in ("P39", "P6")]
        arms = dict(native=0, S_only=1, direct_only=2, mid_only=3, time=4)
        if endpoint == "access_subject_share":
            arms.update({f"access_{a}": i for i, a in enumerate(("none", "subject", "final", "both", "full"))})
        route = [dict(base, row=i, unit=p["pair"] + ":0", subject=p["subject"], pid=p["pid"], form="year_first",
                      stratum="main", source_time=2002, arm=arm, cell=None if arm in ("native", "time") else arm,
                      op="route_cell" if arm not in ("native", "time") else None, role="native" if arm == "native" else "treatment",
                      labels={"source": "w", "base": "g"}, alias_tokens={"g": [0], "w": [1]})
                 for i, (p, arm) in enumerate((p, arm) for p in pairs for arm in arms)]
        write_jsonl(rows, route)
        write_jsonl(scores, [dict(row=r["row"], kind="full", candidate=c, value=v) for r in route
                             for c, v in (("w", arms[r["arm"]]), ("g", 0), ("token:0", arms[r["arm"]]), ("token:1", 0))])
        if e.get("matched_shares"):
            write_json(Path(e.out_dir) / "pairs.json", pairs)
    elif study.endswith("requested_time_recovery"):
        e.inputs.rows, e.inputs.shards = None, [str(tmp_path)]
        write_jsonl(tmp_path / "roster.jsonl", [dict(base, state_id=s, subject_id=s, stratum="known", valid_ids=["g"], elicited=False)
                                               for s in ("s", "failed")])
        write_jsonl(rows, [dict(base, row_key="available", state_id="s", role="treatment", stratum="known",
                                arm="same_time@band", own_time=True, identity="g", labels={"gold": "g"})])
        write_jsonl(scores, [])
        write_json(tmp_path / "manifest.json", {"runs": [{"stages": ["run"], "finished": True}]})
    else:
        write_jsonl(rows, [dict(base, row=i, arm="native", state_kind="annual", done=True, primary_applicable=["g"],
                               identities=[q], endorsed=[q], category=label, presentation_class=label, handover_distance=1, time=2000+i)
                           for i, (q, label) in enumerate((("w", "wrong_period"), ("g", "correct")))])
        if study.endswith("relations"):
            support = str(tmp_path / "support.jsonl")
            e.inputs.update(dict(classes=str(rows), conflicts=str(rows), support=support, pairs=support))
            e.endpoints = []
            write_jsonl(Path(support), [dict(base, correct=False, wrong_period=False, ts=0, gap=0, boundary=1)])
        else:
            archive = tmp_path / (configs[0].study.name if origin else "calibration")
            arms = ("native", "same_time@band", "same_time@band~dose", "sham", "induced", "repair", "repair~dose")
            write_jsonl(archive / "rows.jsonl", [dict(base, row=i, unit="N" if i < 3 else "I", arm=arm,
                        labels={"gold": "g", "alternate": "w", "wp": "w"}, identity=q, done=True,
                        source_unit="a", host_kind="wrong_period_known", match_error=0, stratum="known",
                        margin_stratum="origin_N" if i < 3 else "origin_I")
                        for i, (arm, q) in enumerate(zip(arms, "wgwgwgw"))])
            write_jsonl(archive / "scores.jsonl", [dict(row=i, kind="full", candidate=c, value=v)
                        for i, q in enumerate("wgwgwgw") for c, v in (("g", -1 if q == "w" else 0), ("w", 0))]
                        + [dict(row=i, kind="decode", candidate="literal_fraction", value=.3) for i in (0, 4)])
            trial, score = (str(archive / name) for name in ("rows.jsonl", "scores.jsonl"))
            if study.endswith("write_back"):
                e.min_subjects = 1
                e.inputs.update({k: {model: p} for k, p in dict(native=trial, induced=trial, outcomes=str(rows),
                                                               native_scores=score, induced_scores=score).items()})
            else:
                e.inputs.update(dict(native=trial, induced=trial, origin=trial if origin else None, native_scores=score, induced_scores=score, writes=[]))
                e.update(dict(margin_reweight=True, margin_cuts=[0]))

    out = run(cfg)
    units = [json.loads(line) for line in (out / "estimate_units.jsonl").read_text().splitlines()]
    assert all(isinstance(r, dict) for r in units) and (units or target in {"reanalysis/edge_direction", "reanalysis/misresolution_share"})
    if e.get("matched_shares"):
        result = json.loads((out / "matched-shares.json").read_text())
        assert isfinite(result[endpoint]["paired"]["difference"]["estimate"])
    else:
        result = [json.loads(line) for line in (out / "estimates.jsonl").read_text().splitlines()]
        assert all(isinstance(r, dict) for r in result)
        assert any(r["estimand"] == endpoint and r["estimate"] is not None and isfinite(r["estimate"]) for r in result)
        if study.endswith("requested_time_recovery"):
            assert next(r for r in result if r["estimand"] == endpoint and not r["by"])["estimate"] == .5
    json.dumps([result, units], allow_nan=False)
