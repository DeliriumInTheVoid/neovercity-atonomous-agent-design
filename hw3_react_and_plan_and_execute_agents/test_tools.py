"""Офлайн-перевірки контрактів, каталогу, локальної ChromaDB та запису замовлень."""

import json
import sqlite3
from contextlib import closing

import chromadb
import pytest
from pydantic import ValidationError

from .catalog import candidates, find_builds
from .knowledge import KnowledgeBase
from .schemas import BuildOrder, CompareBuilds, FindBuilds, ReplanDecision, SearchKnowledge
from .tools import call_tool, place_order


SPEC = {"tasks": ["gaming"], "min_uah": 30000, "max_uah": 45000, "gpu": "NVIDIA", "min_ram_gb": 32}


def test_valid_filters():
    assert FindBuilds(**SPEC).gpu == "NVIDIA"
    assert BuildOrder(build_id="pc-1234abcd").build_id == "PC-1234ABCD"


@pytest.mark.parametrize("changes", [
    {"min_uah": 45001}, {"max_uah": -100}, {"max_uah": "40000"}, {"max_uah": True},
    {"tasks": []}, {"tasks": ["ai", "ai"]}, {"tasks": ["anything"]}, {"quiet": 1},
    {"gpu": "integrated", "min_vram_gb": 8}, {"min_ssd_gb": -1}, {"approved": True},
])
def test_invalid_filters(changes):
    with pytest.raises(ValidationError):
        FindBuilds(**(SPEC | changes))


@pytest.mark.parametrize(("schema", "args"), [
    (BuildOrder, {"build_id": "PC-777"}),
    (BuildOrder, {"build_id": "PC-12345678", "approved": True}),
    (CompareBuilds, {"build_ids": ["PC-12345678", "pc-12345678"]}),
    (SearchKnowledge, {"query": "   "}),
    (SearchKnowledge, {"query": "!!!"}),
    (ReplanDecision, {"action": "replan", "updated_steps": []}),
    (ReplanDecision, {"action": "continue", "updated_steps": ["крок"]}),
    (ReplanDecision, {"action": "finish", "answer": ""}),
])
def test_invalid_tool_and_plan_inputs(schema, args):
    with pytest.raises(ValidationError):
        schema.model_validate(args)


def test_budget_and_preferences():
    result = json.loads(call_tool("find_builds", SPEC, [], None))
    assert result["status"] == "ok"
    builds = result["data"]["builds"]
    assert len(set(b["build_id"] for b in builds)) == 3
    for build in builds:
        assert 30000 <= build["total_uah"] == sum(build["parts_uah"].values()) <= 45000
        assert any(p.startswith("NVIDIA") for p in build["parts_uah"])
        assert any(p.startswith(("32 GB DDR", "64 GB DDR", "128 GB DDR")) for p in build["parts_uah"])
    ids = [b["build_id"] for b in builds]
    compared = json.loads(call_tool("compare_builds", {"build_ids": ids}, builds, None))
    assert compared["data"]["comparison"][-1]["extra_uah"] == builds[-1]["total_uah"] - builds[0]["total_uah"]


@pytest.mark.parametrize("task", ["gaming", "office", "ai", "editing", "3d", "coding"])
def test_all_candidates_fit(task):
    builds = list(candidates(FindBuilds(tasks=[task], max_uah=200000)))
    assert builds
    for build in builds:
        assert build["gpu_mm"] <= build["clearance_mm"]
        assert 4 * build["psu_w"] >= 5 * build["load_w"]
        if "Вбудована графіка" in build["parts_uah"]:
            assert task in ("office", "coding")
            assert not any("12400F" in part or part == "AMD Ryzen 5 5600" for part in build["parts_uah"])


def test_no_silent_relaxation():
    none = find_builds(FindBuilds(max_uah=1000, tasks=["office"], wifi=True))
    assert none["builds"] == [] and none["lowest_uah"] > 1000
    impossible = find_builds(FindBuilds(max_uah=80000, tasks=["gaming"], gpu="integrated"))
    assert impossible["builds"] == [] and impossible["lowest_uah"] is None


def test_soft_preference_and_mandatory_features():
    query = FindBuilds(max_uah=50000, tasks=["coding"], wifi=True, quiet=True, prefer=["AMD CPU"])
    options = find_builds(query)["builds"]
    assert options and all("AMD CPU" in b["matches"] for b in options)
    assert all({"Wi-Fi 6 USB", "Silent ATX"} <= b["parts_uah"].keys() for b in options)


def test_soft_options_do_not_break_low_budget():
    base = {"max_uah": 14200, "tasks": ["office"]}
    assert not find_builds(FindBuilds(**base, quiet=True, wifi=True))["builds"]
    offers = find_builds(FindBuilds(**base, prefer=["quiet", "wifi"]))["builds"]
    assert offers and offers[0]["matches"] == []


@pytest.mark.parametrize(("name", "args"), [
    ("invented", {}), ("find_builds", {}), ("place_order", {"build_id": "PC-AAAAAAAA"}),
    ("compare_builds", {"build_ids": ["PC-AAAAAAAA", "PC-BBBBBBBB"]}),
    ("search_knowledge", {"query": "Яка потужність?"}),
])
def test_json_errors(name, args):
    output = json.loads(call_tool(name, args, [], None))
    assert output["status"] == "error" and output["error"] and "data" not in output


def test_real_embedded_chroma():
    kb = KnowledgeBase(chromadb.EphemeralClient())
    for query, expected in (("Як вибрати блок живлення і запас потужності", "psu"),
                            ("Відеопам'ять VRAM для локальних моделей ШІ", "vram-ai")):
        output = json.loads(call_tool("search_knowledge", {"query": query}, [], kb))
        assert output["data"]["count"] == kb.collection.count() >= 8
        assert output["data"]["documents"][0]["id"] == expected


def test_order_idempotency_and_tampering(tmp_path):
    path = tmp_path / "orders.db"
    offers = find_builds(FindBuilds(**SPEC))["builds"]
    decision = {"action": "approve", "request_id": "one"}
    assert json.loads(place_order(path, "two", offers[0], decision, offers))["status"] == "error"
    assert not path.exists()
    for i in (0, 0, 1):
        result = json.loads(place_order(path, "one", offers[i], decision, offers))
        assert result["status"] == ("ok" if i == 0 else "error")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM orders").fetchone() == (1,)
