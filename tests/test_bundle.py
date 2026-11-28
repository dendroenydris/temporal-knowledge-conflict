import json

from src.data.bundle import build_bundle


def _fact(fact_id, states, **extra):
    return {"fact_id": fact_id, "subject_qid": fact_id.split("_")[0], "subject_label": "Land",
            "property_pid": "P6", "property_label": "head of government", "domain": "politics",
            "year_start": states[0][0], "year_end": states[-1][0], "source": "wikidata",
            "states": [{"year": y, "objects": [n for _, n in hs], "object_qids": [q for q, _ in hs]} for y, hs in states],
            **extra}


def _build(*facts):
    data = "".join(json.dumps(f) + "\n" for f in facts).encode()
    return build_bundle(data, source_path_label="/x/timelines.jsonl", contract_version="cv")


A, B = ("Q1", "Ann"), ("Q2", "Bob")


def test_value_status_boundary_and_multivalue():
    b = _build(_fact("S1_P6", [(2000, [A]), (2001, [A]), (2002, [B]), (2003, [A, B]), (2004, [A]), (2005, [A])]))
    status = {s["year"]: s["value_status"] for s in b.annual_states}
    assert status == {2000: "layer1_observed_singleton", 2001: "boundary_uncertain", 2002: "boundary_uncertain",
                      2003: "multivalued_transition", 2004: "layer1_observed_singleton", 2005: "layer1_observed_singleton"}
    gold = {s["year"]: s["gold_id"] for s in b.annual_states}
    assert gold[2000] == "Q1" and gold[2001] is None and gold[2003] is None
    h = b.histories[0]
    assert h["continuity_status"] == "reconstructed_from_contiguous_observations"
    assert [r["object_id"] for r in h["reconstructed_runs"]] == ["Q1", "Q2", "Q1"]
    assert h["observed_recurrence"] and h["reconstructed_runs"][1]["anchor_year"] is None
    assert b.annual_states[0]["source_ids"][0].endswith(":1:0")


def test_gap_blocks_runs_and_canonical_by_frequency():
    b = _build(_fact("S2_P6", [(2000, [("Q1", "Ann")]), (2001, [("Q1", "Anne")]), (2002, [("Q1", "Anne")]),
                              (2005, [("Q1", "Anne")])],
                     identity_aliases={"Q1": {"aliases": ["A. N."], "source": "curated"}}))
    h = b.histories[0]
    assert h["gap_ranges"] == [{"start": 2003, "end": 2004}] and h["reconstructed_runs"] == []
    ident = h["observed_identities"][0]
    assert ident["canonical"] == "Anne" and ident["aliases"] == ["Anne", "A. N.", "Ann"]
    assert ident["alias_source"] == "curated"
    assert h["layer1_provenance"]["dataset"] == "timelines"
