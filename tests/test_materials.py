import hashlib

from src.data.prompts import load_templates
from src.data import materials
from src.data.bundle import Bundle


def test_split_rule_is_sha_ordered_halves():
    subjects = {f"Q{i}" for i in range(1, 8)}
    splits = materials.subject_splits(subjects, reserved={"Q1"})
    ordered = sorted(subjects - {"Q1"}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    assert [splits[s] for s in ordered] == ["discovery"] * 3 + ["held_out"] * 3


def test_applicability_marks_switch_neighbour_uncertain():
    states = [{"history_id": "h", "state_id": f"s{y}", "year": y, "candidate_ids": ids}
              for y, ids in [(2000, ["A"]), (2001, ["B"]), (2002, ["A", "B"]), (2003, [])]]
    oracle = materials.applicability(states)
    assert oracle["s2000"]["uncertain_ids"] == ["B"] and oracle["s2001"]["uncertain_ids"] == ["A"]
    assert oracle["s2002"]["applicable_ids"] == ["A", "B"] and oracle["s2002"]["uncertain_ids"] == []
    assert not oracle["s2003"]["evaluable"]


def _bundle():
    histories, states = [], []
    for subject, holders in [("S1", ["A", "B"]), ("S2", ["C"]), ("S3", ["D"]), ("S4", ["E"])]:
        hid = f"layer1:{subject}_P6"
        histories.append({"history_id": hid, "subject_id": subject, "subject_surface": subject, "property_pid": "P6",
                          "role": "head of government",
                          "observed_identities": [{"object_id": q, "canonical": f"Name {q}", "aliases": [f"Name {q}"],
                                                   "scorer_eligible_aliases": [f"Name {q}"]} for q in holders]})
        for i, q in enumerate(holders):
            states.append({"history_id": hid, "state_id": f"{hid}:{2000 + i}", "subject_id": subject,
                           "subject_surface": subject, "year": 2000 + i, "candidate_ids": [q], "gold_id": q,
                           "canonical": f"Name {q}"})
    return Bundle(histories, states, {})


def test_build_materials_census_and_foils():
    m = materials.build_materials(_bundle(), reserved={"S4"}, foil_seed_key="salt", dictionary_tag="v", templates=load_templates())
    assert len(m["annual-schedule.jsonl"]) == 3 * 4       # 4 states not reserved x P0/P1/Pn
    pn = [r for r in m["annual-schedule.jsonl"] if r["template_id"] == "Pn"][0]
    assert pn["year"] is None and pn["gold_id"] is None and "in 20" not in pn["text"]
    p0 = [r for r in m["annual-schedule.jsonl"] if r["template_id"] == "P0"][0]
    assert p0["text"].startswith(f"In {p0['linked_query_year']}, who was the head of government of ")
    rec = m["recognition-schedule.jsonl"]
    assert all(r["candidate_subject_id"] != "S4" for r in rec)            # a reserved subject is never a foil
    s1 = [r for r in rec if r["subject_id"] == "S1"]
    assert {r["candidate_id"] for r in s1 if not r["assertion_true"]} <= {"C", "D"}
    pairs = {r["prompt_id"]: r["matched_prompt_id"] for r in rec}
    assert all(pairs[v] == k for k, v in pairs.items())
    bank = next(b for b in m["candidate-inventory.jsonl"] if b["subject_id"] == "S2")
    assert len(bank["foils"]) == 1 and bank["matched_control_complete"]
    assert m["identity-dictionary.json"]["alias_to_identity"]["name a"] == "A"


def test_materials_without_splits():
    m = materials.build_materials(_bundle(), reserved={"S4"}, foil_seed_key="salt", dictionary_tag="v",
                                  templates=load_templates(), with_splits=False)
    assert {r["split"] for f in ("annual-schedule.jsonl", "recall-schedule.jsonl", "recognition-schedule.jsonl")
            for r in m[f]} == {None}


def test_select_keeps_foils_and_ledger_uses_weights():
    b = _bundle()
    census = materials.build_materials(b, reserved=set(), foil_seed_key="salt", dictionary_tag="v", templates=load_templates())
    rows = [{"subject_id": "S1", "candidate_stratum": "2", "median_daily_views_2022": "40.5",
             "inclusion_probability": 0.5, "design_weight": 2.0, "existing_split": "discovery"}]
    ledger = materials.sampling_ledger(b, census, rows)
    out = materials.select(census, {"S1"}, ledger)
    assert {r["subject_id"] for r in out["annual-schedule.jsonl"]} == {"S1"}
    assert out["candidate-inventory.jsonl"] == census["candidate-inventory.jsonl"]
    assert ledger == [{"subject_id": "S1", "history_id": "layer1:S1_P6", "property_pid": "P6",
                       "relation": "head of government", "historical_candidate_count": 2, "candidate_stratum": "2",
                       "median_daily_views_2022": 40.5, "inclusion_probability": 0.5, "design_weight": 2.0,
                       "split": "discovery"}]
