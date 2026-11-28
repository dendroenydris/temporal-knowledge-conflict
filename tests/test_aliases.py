from src.data import aliases


def _history(hid, *identities):
    return {"history_id": hid, "observed_identities": [
        {"object_id": q, "canonical": names[0], "aliases": list(names)} for q, names in identities]}


def test_two_keys_differ_on_inner_punctuation():
    assert aliases.collision_key("Smith, J.") == aliases.collision_key("smith j") == "smith j"
    assert aliases.answer_key(" Smith,  J. ") == "smith, j"


def test_collision_excludes_shared_name_from_scoring_only():
    hs = [_history("h1", ("Q1", ["John Smith", "J. Smith"])), _history("h2", ("Q2", ["John  SMITH"]))]
    report = aliases.audit_collisions(hs, contract_version="v")
    assert [c["qids"] for c in report["collisions"]] == [["Q1", "Q2"]]
    states = [{"observed_value_id": "Q1"}, {"observed_value_id": None}]
    aliases.apply_alias_policy(hs, states, report)
    q1 = hs[0]["observed_identities"][0]
    assert q1["scorer_eligible_aliases"] == ["J. Smith"] and q1["ambiguous_aliases"] == ["John Smith"]
    assert states[1] == {"observed_value_id": None, "scorer_eligible_aliases": [], "ambiguous_aliases": []}


def test_identity_dictionary_first_canonical_and_ambiguous_keys():
    hs = [_history("h1", ("Q1", ["Ann"]), ("Q2", ["Bo"])), _history("h2", ("Q1", ["Anne"]))]
    for h in hs:
        for i in h["observed_identities"]:
            i["scorer_eligible_aliases"] = ["Shared"] if i["object_id"] == "Q2" else i["aliases"] + ["Shared"]
    d = aliases.identity_dictionary(hs, version="x")
    assert d["identities"]["Q1"] == {"canonical": "Ann", "aliases": ["Ann", "Anne"]}
    assert d["alias_to_identity"] == {"ann": "Q1", "anne": "Q1"}
    assert d["ambiguous_aliases"] == {"shared": ["Q1", "Q2"]}
