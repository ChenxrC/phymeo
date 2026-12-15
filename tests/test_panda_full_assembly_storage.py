"""Recoverable, bounded assembly experiment storage, without hardware dependencies."""

import gzip
import hashlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest


@pytest.fixture
def api(monkeypatch):
    t = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import _panda_full_assembly_storage as store
    return t, store


def payload(t, update, mode="sgs"):
    layer = t.nn.Linear(2, 1)
    opt = t.optim.Adam(layer.parameters(), lr=.001)
    layer(t.ones(1, 2)).sum().backward()
    opt.step()
    metric = dict(mode=mode, update=update, sampled_reset_indices=[1, 54, 0, 54], success=[True, False, None, True],
                  training=dict(worlds=4, successes=2), optimization=dict(samples=14))
    return dict(mode=mode, update=update, contract={"bank": "test"}, actor=layer.state_dict(), optimizer=opt.state_dict(),
                sampler=dict(indices=[5, 2, 3], visits=[173, 251], rng={"state": 10**28}),
                rng={"torch": t.get_rng_state()}, metrics=metric)


def test_null_controls_survive_reopen_as_immutable_metadata(api, tmp_path):
    _, mod = api
    store = mod.AssemblyStorage(tmp_path)
    result = {"contract": {"epochs": 3}, "results": {"holdout/hold_reset": {"outcomes": [False]}}}
    store.write_json("null-controls.json", result)
    reopened = mod.AssemblyStorage(tmp_path)
    reopened.write_json("null-controls.json", result)
    assert json.loads((tmp_path / "null-controls.json").read_bytes()) == result
    with pytest.raises(ValueError, match="immutable"):
        reopened.write_json("null-controls.json", {"results": {}})
    with pytest.raises(ValueError, match="unknown"):
        reopened.write_json("../null-controls.json", result)


def test_exact_state_full_metrics_retention_and_independent_method(api, tmp_path):
    t, mod = api
    s = mod.AssemblyStorage(tmp_path, keep_full=2)
    s.write_json("config.json", {"version": 1})
    s.write_json("config.json", {"version": 1})
    with pytest.raises(ValueError, match="differs"):
        s.write_json("config.json", {"version": 2})
    assert s.load("sgs") is None
    s.commit("uniform", payload(t, 1, "uniform"))
    directory = tmp_path / "sgs"
    unrelated = directory / "update-12345-other.json.gz"
    unrelated.write_bytes(b"other work")
    for idx in range(1, 6):
        state = payload(t, idx)
        s.commit("sgs", state)
    got = s.load("sgs")
    assert got["update"] == 5 and got["sampler"] == state["sampler"] and got["contract"] == state["contract"]
    assert all(t.equal(v, got["actor"][k]) for k, v in state["actor"].items())
    for param, values in state["optimizer"]["state"].items():
        assert all(t.equal(v, got["optimizer"]["state"][param][k]) for k, v in values.items())
    assert state["optimizer"]["param_groups"] == got["optimizer"]["param_groups"]
    assert t.equal(state["rng"]["torch"], got["rng"]["torch"])
    assert s.load("uniform")["update"] == 1
    assert unrelated.read_bytes() == b"other work"
    assert sorted(p.name for p in directory.glob("checkpoint-*.gz")) == sorted(mod.SLOTS)
    assert sorted(p.name for p in directory.glob("update-?????.json.gz")) == ["update-00004.json.gz", "update-00005.json.gz"]
    for idx in range(1, 6):
        summary = json.loads((directory / f"update-{idx:05d}.summary.json").read_bytes())
        assert summary["summary"]["training"] == {"worlds": 4, "successes": 2}
    raw = (directory / "update-00005.json.gz").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == summary["metrics_sha256"]
    assert json.loads(gzip.decompress(raw)) == state["metrics"]


def test_write_failure_before_commit_keeps_previous_and_retries(api, tmp_path, monkeypatch):
    t, mod = api
    s = mod.AssemblyStorage(tmp_path)
    s.commit("sgs", payload(t, 1))
    old_head = (tmp_path / "sgs" / mod.HEAD).read_bytes()
    replace = mod.os.replace
    def fail_at_pointer(src, dst):
        if Path(dst).name == mod.HEAD:
            raise OSError("simulated full disk")
        replace(src, dst)
    monkeypatch.setattr(mod.os, "replace", fail_at_pointer)
    with pytest.raises(OSError, match="full disk"):
        s.commit("sgs", payload(t, 2))
    assert (tmp_path / "sgs" / mod.HEAD).read_bytes() == old_head
    assert (tmp_path / "sgs" / mod.PENDING).exists()
    s = mod.AssemblyStorage(tmp_path)
    assert s.load("sgs")["update"] == 1
    assert not (tmp_path / "sgs" / "update-00002.json.gz").exists()
    assert not (tmp_path / "sgs" / mod.PENDING).exists()
    assert not (tmp_path / "sgs" / mod.TMP).exists()
    monkeypatch.setattr(mod.os, "replace", replace)
    s.commit("sgs", payload(t, 2))
    assert s.load("sgs")["update"] == 2


def test_budget_includes_other_method_unmanaged_and_temporary_files(api, tmp_path):
    t, mod = api
    s = mod.AssemblyStorage(tmp_path)
    s.commit("uniform", payload(t, 1, "uniform"))
    s.commit("sgs", payload(t, 1))
    extra = tmp_path / "notes.txt"
    extra.write_bytes(b"keep" * 17)
    current = s.preflight()["used_bytes"]
    limited = mod.AssemblyStorage(tmp_path, budget_bytes=current + 128)
    with pytest.raises(OSError, match="extra bytes"):
        limited.commit("sgs", payload(t, 2))
    assert limited.load("sgs")["update"] == 1
    assert limited.load("uniform")["update"] == 1
    assert extra.read_bytes() == b"keep" * 17
    assert not (tmp_path / "sgs" / "update-00002.json.gz").exists()


def test_physical_disk_full_or_unsupported_payload_preserves_committed_weights(api, tmp_path, monkeypatch):
    t, mod = api
    s = mod.AssemblyStorage(tmp_path)
    s.commit("sgs", payload(t, 1))
    state = payload(t, 2)
    state["unsupported"] = t.nn.ReLU()
    with pytest.raises(pickle.UnpicklingError):
        s.commit("sgs", state)
    del state["unsupported"]
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(OSError, match="filesystem_free=1"):
        s.commit("sgs", state)
    assert s.load("sgs")["update"] == 1


def test_unowned_destination_and_unrelated_old_files_are_preserved(api, tmp_path):
    t, mod = api
    directory = tmp_path / "sgs"
    directory.mkdir()
    existing = directory / "update-00001.json.gz"
    existing.write_bytes(b"another experiment")
    s = mod.AssemblyStorage(tmp_path, keep_full=1)
    with pytest.raises(FileExistsError, match="unbound"):
        s.commit("sgs", payload(t, 1))
    assert existing.read_bytes() == b"another experiment"
    existing.rename(directory / "update-00000.json.gz")
    (directory / "update-00000.summary.json").write_text("unrelated", encoding="utf8")
    s.commit("sgs", payload(t, 1))
    s.commit("sgs", payload(t, 2))
    assert (directory / "update-00000.json.gz").read_bytes() == b"another experiment"


def test_only_verified_previous_can_recover_and_migrate_legacy(api, tmp_path):
    t, mod = api
    d = tmp_path / "sgs"
    d.mkdir()
    t.save(payload(t, 8), d / "latest.pt")
    with pytest.raises(ValueError, match="trusted legacy_sha256"):
        mod.AssemblyStorage(tmp_path).load("sgs")
    with pytest.raises(ValueError, match="differs from its trusted"):
        mod.AssemblyStorage(tmp_path, legacy_sha256={"sgs": "0" * 64}).load("sgs")
    trusted = hashlib.sha256((d / "latest.pt").read_bytes()).hexdigest()
    s = mod.AssemblyStorage(tmp_path, legacy_sha256={"sgs": trusted})
    assert s.load("sgs")["update"] == 8
    s.commit("sgs", payload(t, 9))
    head = json.loads((d / mod.HEAD).read_bytes())
    assert head["previous"]["file"] == "latest.pt"
    s.commit("sgs", payload(t, 10))
    assert not (d / "latest.pt").exists()
    head = json.loads((d / mod.HEAD).read_bytes())
    (d / head["current"]["file"]).write_bytes(b"corrupt")
    with pytest.warns(RuntimeWarning, match="recovering assembly update 9"):
        assert s.load("sgs")["update"] == 9
    with pytest.warns(RuntimeWarning):
        s.commit("sgs", payload(t, 10))
    assert s.load("sgs")["update"] == 10
    head = json.loads((d / mod.HEAD).read_bytes())
    for name in ("current", "previous"):
        (d / head[name]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="no intact"):
        s.load("sgs")
