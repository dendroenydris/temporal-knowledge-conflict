"""Data build steps from the fact and subject snapshot via `python -m src.run data=<step>`."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from src.data import prompts
from src.data import applicability, bundle as bundle_mod, cohort, materials, package, rebound, reference_rule, templama
from src.data.excluded_subjects import EXCLUDED_SUBJECTS
from src.data.history import read_support
from src.data.live import fetch_snapshot
from src.utils.formats import csv_bytes, json_bytes, jsonl_bytes, read_json, read_jsonl, sha256_bytes, sha256_file


def _write(out_dir: Path, files: dict[str, bytes], *, config: dict, inputs: dict, counts: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_bytes(data)
    shas = {name: sha256_bytes(data) for name, data in files.items()}
    (out_dir / "manifest.json").write_bytes(json_bytes(
        {"config": config, "inputs": inputs, "outputs": shas, "counts": counts}))
    return shas


def _input_hashes(*paths) -> dict[str, str]:
    return {str(path): sha256_file(path) for path in paths}


def _load_bundle(directory) -> bundle_mod.Bundle:
    directory = Path(directory)
    return bundle_mod.Bundle(read_jsonl(directory / "histories.jsonl"),
                             read_jsonl(directory / "annual-states.jsonl"), {})


def _load_census(config) -> tuple[bundle_mod.Bundle, dict]:
    """The bundle and the materials of every subject not reserved."""
    bundle = _load_bundle(config["bundle_dir"])
    reserved = set(Path(config["reserved_subjects"]).read_text().split())
    templates = prompts.load_templates(config.get("question_templates", prompts.DEFAULT_TEMPLATES))
    census = materials.build_materials(bundle, reserved=reserved, foil_seed_key=config["foil_seed_key"],
                                       dictionary_tag=config["dictionary_tag"], templates=templates)
    return bundle, census


def _bundle_inputs(config) -> dict[str, str]:
    directory = Path(config["bundle_dir"])
    return _input_hashes(directory / "histories.jsonl", directory / "annual-states.jsonl",
                         Path(config["reserved_subjects"]))


def build_download(config: dict) -> dict:
    """The snapshot files from the published dataset; files already present are kept."""
    out = Path(config["output_dir"])
    missing = [name for name in config["files"] if not (out / name).exists()]
    if missing:
        from huggingface_hub import hf_hub_download
        for name in missing:
            hf_hub_download(config["repository"], name, repo_type="dataset", revision=config.get("revision"), local_dir=out)
    return {name: sha256_file(out / name) for name in config["files"]}


def build_source(config: dict) -> dict:
    if config["source"]["kind"] != "live":
        raise ValueError("data=source requires data.source.kind=live")
    inventory = Path(config["inventory"])
    pairs = [line.split() for line in inventory.read_text().splitlines() if line.strip()]
    facts, subjects = fetch_snapshot(pairs, config["source"])
    return _write(Path(config["output_dir"]), {"facts.jsonl": jsonl_bytes(facts, sort_keys=False),
                                               "subjects.csv": csv_bytes(subjects)},
                  config=config, inputs=_input_hashes(inventory), counts={"facts": len(facts)})


def build_bundle(config: dict) -> dict:
    source = config["facts"]
    data = jsonl_bytes(package.observations(read_jsonl(source)), sort_keys=False)
    b = bundle_mod.build_bundle(data, source_path_label=config["source_path_label"],
                                contract_version=config["contract_version"])
    files = {"histories.jsonl": jsonl_bytes(b.histories, sort_keys=True),
             "annual-states.jsonl": jsonl_bytes(b.annual_states, sort_keys=True),
             "identity-collisions.json": json_bytes(b.collisions)}
    counts = {"histories": len(b.histories), "annual_states": len(b.annual_states),
              "subjects": len({h["subject_id"] for h in b.histories}),
              "value_status": dict(Counter(s["value_status"] for s in b.annual_states)),
              "alias_collisions": b.collisions["counts"]}
    return _write(Path(config["output_dir"]), files, config=config,
                  inputs=_input_hashes(source), counts=counts)


def build_cohort(config: dict) -> dict:
    bundle, census = _load_census(config)
    rows = cohort.frame(census, bundle.histories, _popularity(config))
    selected, strata = cohort.sample(rows, threshold=config["threshold"], seed=config["seed"],
                                     per_stratum_target=config["per_stratum_target"], total=config["total"])
    files = {"frame.csv": csv_bytes(rows), "selected.csv": csv_bytes(selected),
             "subject-ids.txt": "".join(r["subject_id"] + "\n" for r in selected).encode()}
    counts = {"frame_subjects": len(rows), "pageview_status": dict(Counter(r["pageview_status"] for r in rows)),
              "strata": strata, "eligible": sum(s["eligible"] for s in strata.values()), "selected": len(selected)}
    inputs = {**_bundle_inputs(config), **_input_hashes(config["facts"], config["subjects"])}
    return _write(Path(config["output_dir"]), files, config=config, inputs=inputs, counts=counts)


def build_materials(config: dict) -> dict:
    bundle, census = _load_census(config)
    cohort_dir = Path(config["cohort_dir"])

    def read_csv(name):
        with (cohort_dir / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    selected = read_csv("selected.csv")
    inputs = {**_bundle_inputs(config), **_input_hashes(cohort_dir / "frame.csv", cohort_dir / "selected.csv")}
    shas = {}
    for name in config["selections"]:
        if name == "sample":
            rows = selected
        elif name == "census_remainder":
            rows = cohort.census_remainder(read_csv("frame.csv"), selected, threshold=config["threshold"])
        elif name == "below_threshold":
            rows = cohort.below_threshold(read_csv("frame.csv"), threshold=config["threshold"])
        else:
            raise KeyError(name)
        ledger = [] if name == "below_threshold" else materials.sampling_ledger(bundle, census, rows)
        out = materials.select(census, {r["subject_id"] for r in rows}, ledger)
        files = {n: json_bytes(v) if n.endswith(".json") else jsonl_bytes(v, sort_keys=True) for n, v in out.items()}
        counts = {"subjects": len(rows), "histories": len(out["recall-schedule.jsonl"]),
                  "annual_states": len(out["annual-schedule.jsonl"]) // len(prompts.FORMS),
                  "prompts": {n: len(v) for n, v in out.items() if n.endswith(".jsonl")}}
        shas[name] = _write(Path(config["output_dir"]) / name, files, config=config, inputs=inputs, counts=counts)
    return shas


def build_support(config: dict) -> dict:
    rows = package.support_rows(read_jsonl(config["facts"]))
    materials_dir = Path(config["materials_dir"])
    dictionary_path = materials_dir / "identity-dictionary.json"
    scope = {r["history_id"] for r in read_jsonl(materials_dir / "candidate-inventory.jsonl")}
    dictionary = applicability.extend_dictionary(read_json(dictionary_path), rows, scope,
                                           contract_version=config["contract_version"])
    files = {config["output_name"]: jsonl_bytes(rows, sort_keys=False),
             "identity-dictionary.json": applicability.dictionary_bytes(dictionary)}
    counts = {"facts": len(rows), "state_rows": sum(len(r["states"]) for r in rows),
              "rows_with_applicable": sum(bool(s["object_qids"]) for r in rows for s in r["states"]),
              "dictionary_identities": len(dictionary["identities"])}
    return _write(Path(config["output_dir"]), files, config=config,
                  inputs=_input_hashes(config["facts"], dictionary_path), counts=counts)


def build_rebound(config: dict) -> dict:
    support_dir = Path(config["support_dir"])
    support_path = support_dir / config["support_name"]
    dictionary_path = support_dir / "identity-dictionary.json"
    catalog = applicability.holder_catalog(read_jsonl(support_path), contract_version=config["contract_version"])
    supports = read_support(support_path)
    dictionary = dictionary_path.read_bytes()
    excluded = EXCLUDED_SUBJECTS

    def keep(rows):
        return [r for r in rows if r["subject_id"] not in excluded]

    shas = {}
    for name in config["selections"]:
        selection_dir = Path(config["materials_dir"]) / name

        def read(file_name):
            return read_jsonl(selection_dir / file_name)

        out = rebound.rebind(read("annual-schedule.jsonl"), read("candidate-inventory.jsonl"),
                             read("recognition-schedule.jsonl"), supports, catalog, tier=config["tier"])
        rows = {"annual-schedule.jsonl": out["annual"], "candidate-inventory.jsonl": out["inventory"],
                "recognition-schedule.jsonl": out["recognition"], "recall-schedule.jsonl": read("recall-schedule.jsonl"),
                "sampling-ledger.jsonl": read("sampling-ledger.jsonl")}
        files = {f: jsonl_bytes(keep(v), sort_keys=True) for f, v in rows.items()}
        files["excluded-candidate-inventory.jsonl"] = jsonl_bytes(
            [r for r in out["inventory"] if r["subject_id"] in excluded], sort_keys=True)
        files["excluded-annual-schedule.jsonl"] = jsonl_bytes(
            [r for r in out["annual"] if r["subject_id"] in excluded], sort_keys=True)
        files["recognition-missing.json"] = json.dumps(out["recognition_missing"], sort_keys=True).encode()
        files["identity-dictionary.json"] = dictionary
        inputs = _input_hashes(support_path, dictionary_path,
                               *(selection_dir / f for f in (*rows, "identity-dictionary.json")))
        p0 = [r for r in out["annual"] if r["template_id"] == "P0"]
        counts = {"rows": {f: {"rebound": len(v), "kept": len(keep(v))} for f, v in rows.items()},
                  "p0_states": len(p0), "p0_eligible": sum(r["single_answer_eligible"] for r in p0),
                  "p0_evaluable": sum(r["applicability"]["evaluable"] for r in p0),
                  "value_status": {s: sum(r["value_status"] == s for r in p0) for s in sorted({r["value_status"] for r in p0})}}
        shas[name] = _write(Path(config["output_dir"]) / name, files, config=config, inputs=inputs, counts=counts)
    return shas


def _popularity(config):
    values = package.subject_popularity(config["subjects"], read_jsonl(config["facts"]))
    return values.__getitem__


def build_metadata(config: dict) -> dict:
    facts = config["facts"]
    design = config["reference_rule_design"]
    files = package.metadata(read_jsonl(facts))
    files["reference-rule-plan.json"] = reference_rule.build(read_jsonl(design))
    return _write(Path(config["output_dir"]), files, config=config, inputs=_input_hashes(facts, design),
                  counts={"artifact_files": len(files)})


def build_reserve(config: dict) -> dict:
    """Build frame, annual materials (unsplit), and rebound materials for above-threshold reserved subjects."""
    bundle = _load_bundle(config["bundle_dir"])
    everyone = {h["subject_id"] for h in bundle.histories}
    reserved = set(Path(config["reserved_subjects"]).read_text().split())
    templates = prompts.load_templates(config.get("question_templates", prompts.DEFAULT_TEMPLATES))

    def census(subjects):
        return materials.build_materials(bundle, reserved=everyone - subjects, foil_seed_key=config["foil_seed_key"],
                                         dictionary_tag=config["dictionary_tag"], templates=templates,
                                         with_splits=False)
    rows = cohort.frame(census(reserved), bundle.histories, _popularity(config))
    reserve = census({r["subject_id"] for r in cohort.eligible(rows, threshold=config["threshold"])})
    support_dir = Path(config["support_dir"])
    support_path = support_dir / config["support_name"]
    support_rows = read_jsonl(support_path)
    catalog = applicability.holder_catalog(support_rows, contract_version=config["contract_version"])
    out = rebound.rebind(reserve["annual-schedule.jsonl"], reserve["candidate-inventory.jsonl"], [],
                         read_support(support_path), catalog, tier=config["tier"])
    dictionary = applicability.extend_dictionary(reserve["identity-dictionary.json"], support_rows,
                                           {r["history_id"] for r in reserve["candidate-inventory.jsonl"]},
                                           contract_version=config["contract_version"])
    files = {"frame.csv": csv_bytes(rows),
             "materials/annual-schedule.jsonl": jsonl_bytes(reserve["annual-schedule.jsonl"], sort_keys=True),
             "materials/candidate-inventory.jsonl": jsonl_bytes(reserve["candidate-inventory.jsonl"], sort_keys=True),
             "materials/identity-dictionary.json": json_bytes(reserve["identity-dictionary.json"]),
             "rebound/annual-schedule.jsonl": jsonl_bytes(out["annual"], sort_keys=True),
             "rebound/candidate-inventory.jsonl": jsonl_bytes(out["inventory"], sort_keys=True),
             "rebound/identity-dictionary.json": applicability.dictionary_bytes(dictionary)}
    p0 = [r for r in out["annual"] if r["template_id"] == "P0"]
    counts = {"reserved_subjects": len(rows), "pageview_status": dict(Counter(r["pageview_status"] for r in rows)),
              "subjects": len({r["subject_id"] for r in reserve["candidate-inventory.jsonl"]}),
              "histories": len(reserve["candidate-inventory.jsonl"]), "prompts": len(reserve["annual-schedule.jsonl"]),
              "p0_states": len(p0), "p0_eligible": sum(r["single_answer_eligible"] for r in p0)}
    return _write(Path(config["output_dir"]), files, config=config,
                  inputs={**_bundle_inputs(config), **_input_hashes(config["facts"], config["subjects"], support_path)}, counts=counts)



def build_templama(config: dict) -> dict:
    from urllib.request import urlretrieve

    splits = config.get("splits", ["test"])
    if not splits or len(set(splits)) != len(splits) or set(splits) - {"train", "val", "test"}:
        raise ValueError("TempLAMA splits must be a nonempty list of distinct public split names")
    sources = {s: Path(config["source"].format(split=s)) for s in splits}
    for split, source in sources.items():
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            pending = source.with_suffix(".pending")
            urlretrieve(config["url"].format(split=split), pending)
            pending.replace(source)
    rows = {s: read_jsonl(p) for s, p in sources.items()}
    files, counts = templama.convert(rows, position_holders=config.get("position_holders", False))
    return _write(Path(config["output_dir"]), files, config=config, inputs=_input_hashes(*sources.values()),
                  counts={"source_rows": sum(map(len, rows.values())), **counts})

STEPS = {"download": build_download, "source": build_source, "bundle": build_bundle, "cohort": build_cohort,
         "materials": build_materials, "support": build_support, "rebound": build_rebound,
         "reserve": build_reserve, "metadata": build_metadata, "templama": build_templama}


def run(step: str, config: dict) -> dict:
    """Build ``step`` from its resolved config; returns the sha256 of every output file."""
    return STEPS[step](config)
