import json
from types import SimpleNamespace

from omegaconf import OmegaConf

from src import run
from src.study.units import frames_config
from src.utils.paths import latest_run


def test_estimate_only_does_not_replace_producer(tmp_path, monkeypatch):
    cfg = OmegaConf.create({
        "paths": {"output_dir": str(tmp_path)},
        "model": {"name": "m"},
        "study": {"module": "s", "name": "s", "stages": ["run"]},
    })
    stages = {"run": lambda *args: None, "estimate": lambda *args: None}
    monkeypatch.setattr(run, "importlib", SimpleNamespace(import_module=lambda name: SimpleNamespace(STAGES=stages)))
    base = run.runs_base(cfg)
    producer = run.run_study(cfg)
    assert latest_run(base) == producer
    cfg.study.stages = ["estimate"]
    estimates = run.run_study(cfg)
    assert estimates != producer and (estimates / "manifest.json").is_file()
    assert latest_run(base) == producer


def test_frame_config_comes_from_fit(tmp_path):
    fit = {"config": {"study": {"sites": [1]}}}
    estimate = {"stages": ["estimate"], "config": {"study": {"sites": [2]}}}
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [fit, estimate]}))
    assert frames_config(tmp_path) == fit["config"]["study"]


def test_manifest_reuse_checks_resolved_config(tmp_path):
    config = {
        "paths": {"output_dir": "new", "logs_dir": "logs", "data_dir": "data"},
        "model": {"name": "m"},
        "study": {"out_dir": "new/run", "inputs": {"rows": "rows.jsonl"}, "stages": ["run"]},
    }
    expected = run.reusable_config(config)
    config["paths"]["output_dir"] = "old"
    config["paths"]["logs_dir"] = "old/logs"
    config["study"]["out_dir"] = "old/run"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": [{"config": config, "git": {"commit": "old"}, "started": "old"}]}))
    assert run.manifest_matches(tmp_path, expected)
    config["study"]["inputs"]["rows"] = "different.jsonl"
    manifest.write_text(json.dumps({"runs": [{"config": config}]}))
    assert not run.manifest_matches(tmp_path, expected)
    manifest.write_text("{")
    assert not run.manifest_matches(tmp_path, expected)


def test_git_state_without_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("TKC_COMMIT", "built-revision")
    assert run.git_state(tmp_path) == {"commit": "built-revision", "dirty": None}
    monkeypatch.delenv("TKC_COMMIT")
    assert run.git_state(tmp_path) == {"commit": None, "dirty": None}
