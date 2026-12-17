"""The fast suite must fail closed. Full shards must partition actual node IDs."""

import csv
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

runner = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/test.py"))


def select(nodes, part, start=None):
    items = [SimpleNamespace(nodeid=node) for node in nodes]
    excluded = []
    hook = SimpleNamespace(pytest_deselected=lambda items: excluded.extend(items))
    partition = runner["Partition"](part, start)
    partition.pytest_collection_modifyitems(SimpleNamespace(hook=hook), items)
    assert len(nodes) == len(items) + len(excluded)
    return [item.nodeid for item in items]


def test_shards_keep_parameter_identity_and_support_inclusive_resume():
    nodes = [f"tests/example.py::test_case[world-{i}]" for i in range(100)]
    first = select(nodes, (1, 2))
    second = select(nodes, (2, 2))
    assert not set(first).intersection(second)
    assert sorted(first + second) == sorted(nodes)
    assert select(nodes[::-1], (1, 2)) == first[::-1]
    assert select(nodes, (1, 2), first[3]) == first[3:]
    with pytest.raises(pytest.UsageError, match="resume node"):
        select(nodes, (1, 2), second[0])


def test_budget_reports_first_unstarted_case_and_interrupts(monkeypatch):
    clock = iter([10., 69., 70.])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    budget = runner["TimeBudget"](1)
    budget.pytest_runtest_protocol(SimpleNamespace(nodeid="first"))
    budget.pytest_runtest_protocol(SimpleNamespace(nodeid="second"))
    with pytest.raises(pytest.exit.Exception, match='--resume-from "third"') as exc:
        budget.pytest_runtest_protocol(SimpleNamespace(nodeid="third"))
    assert exc.value.returncode == pytest.ExitCode.INTERRUPTED


@pytest.mark.parametrize(("path", "marks", "expected"), [
    ("tests/core/test_step.py", set(), "product"),
    ("tests/collision/test_contact.py", set(), "collision"),
    ("tests/scale/test_worlds.py", {"slow"}, "scale"),
    ("tests/scale/test_worlds.py", {"mujoco_reference"}, "reference"),
    ("tests/sim_v1/test_solver_xpbd.py", {"tyx"}, "solver"),
    ("tests/test_phycore_runtime.py", {"cuda", "numerical"}, "numerical"),
    ("tests/test_phycore_runtime.py", {"cuda", "mujoco_reference"}, "reference"),
    ("tests/training/test_sampler.py", {"slow"}, "experiment"),
    ("tests/test_unclassified.py", set(), "legacy"),
    ("tests/sim_v1/test_batch_queries.py", set(), "sim"),
    ("tests/archive/test_external_mujoco_tyx.py", {"cuda"}, "archive"),
    ("tests/research/test_articulated_measurement.py", set(), "experiment"),
])
def test_group_assignment(path, marks, expected):
    assert runner["group_for"](path, marks) == expected


def test_every_test_module_has_a_home_even_without_optional_dependencies():
    root = runner["ROOT"]
    unknown = []
    for pattern in ("test_*.py", "*_test.py"):
        for source in (root / "tests").rglob(pattern):
            path = source.relative_to(root).as_posix()
            if runner["group_for"](path, set()) == "legacy":
                unknown.append(path)
    assert not unknown, f"Assign new modules in tools/test.py before review: {sorted(unknown)}"


@pytest.mark.parametrize("group", ["solver", "experiment"])
def test_early_filter_keeps_all_eligible_modules(group):
    root = runner["ROOT"]
    partition = runner["Partition"]((1, 1), None, group)
    for source in (root / "tests").rglob("test_*.py"):
        path = source.relative_to(root).as_posix()
        possible = {runner["group_for"](path, marks) for marks in (
            set(), {"tyx"}, {"slow"}, {"numerical"}, {"mujoco_reference"},
        )}
        ignored = partition.pytest_ignore_collect(source)
        assert (ignored is True) == (group not in possible), path
    assert partition.pytest_ignore_collect(root / "tests") is None


def test_inventory_separates_skipped_modules_from_collected_cases(tmp_path):
    inventory = tmp_path / "reports" / "tests.csv"
    part = runner["Partition"]((1, 1), None, "solver", inventory)
    part.pytest_collectreport(SimpleNamespace(skipped=True, outcome="skipped", nodeid="tests/test_old.py"))
    nodes = [SimpleNamespace(nodeid=name, iter_markers=lambda: ()) for name in (
        "tests/test_phycore_runtime.py::test_step[1]", "tests/core/test_step.py::test_case",
    )]
    part.pytest_collection_modifyitems(SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: None)), nodes)
    assert len(nodes) == 1
    with inventory.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["collection"], r["group"], r["nodeid"]) for r in rows] == [
        ("collected", "solver", nodes[0].nodeid), ("skipped", "", "tests/test_old.py"),
    ]


@pytest.mark.parametrize("failure", ["runtime", "collection", "external"])
def test_required_suite_rejects_unqualified_success(monkeypatch, failure):
    checks = runner["RequiredTests"]()
    session = SimpleNamespace(exitstatus=pytest.ExitCode.OK)
    if failure == "external":
        monkeypatch.setitem(sys.modules, "mujoco", object())
    elif failure == "collection":
        checks.pytest_collectreport(SimpleNamespace(skipped=True))
    else:
        checks.pytest_runtest_logreport(SimpleNamespace(skipped=True))
    checks.pytest_sessionfinish(session, session.exitstatus)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED


def test_numerical_gate_detects_missing_module_or_parameter_before_execution():
    required = runner["NUMERICAL_REQUIRED"]
    assert len(required) == 15
    checks = runner["RequiredItems"](required)
    session = SimpleNamespace(items=[SimpleNamespace(nodeid=node) for node in required])
    session.items.append(SimpleNamespace(nodeid="tests/test_extra.py::test_new"))
    checks.pytest_collection_finish(session)
    session.items = [item for item in session.items if "collision.py" not in item.nodeid]
    with pytest.raises(pytest.UsageError, match=r"test_fanuc_finite_pose_convex_collision\[64\]"):
        checks.pytest_collection_finish(session)
    runner["RequiredItems"]().pytest_collection_finish(session)


def test_selected_numerical_skips_cannot_qualify_or_hide_interrupts():
    checks = runner["RequiredItems"]()
    checks.pytest_runtest_logreport(SimpleNamespace(skipped=True))
    for code in (pytest.ExitCode.OK, pytest.ExitCode.INTERRUPTED):
        session = SimpleNamespace(exitstatus=code)
        checks.pytest_sessionfinish(session, code)
        assert session.exitstatus == (code or pytest.ExitCode.TESTS_FAILED)
