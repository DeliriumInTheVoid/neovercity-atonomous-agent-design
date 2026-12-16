"""Перевіряємо, що збіг статусу й назви інструмента недостатній для зарахування."""

import json
from pathlib import Path

import pytest

from .demo import APPROVE, CASES, assess


def tech_case():
    expected = CASES["tech"]
    result = {"status": "faq", "answer": expected.answer}
    tree = {"outputs": {"status": "faq"}, "child_runs": [
        {"name": "triage", "run_type": "llm", "outputs": {"action": "tech"}},
        {"name": "handoff", "run_type": "chain", "outputs": {"target": "tech"}},
        {"name": "tech", "run_type": "llm", "outputs": {"action": "faq_login"}},
        {"name": "search_faq", "run_type": "tool", "inputs": {"query": "вхід"},
         "outputs": {"topic": "вхід", "answer": expected.answer}},
        {"name": "output_guardrail", "run_type": "chain", "outputs": {"answer": expected.answer}},
    ]}
    return expected, result, tree


@pytest.mark.parametrize("field", ["decisions", "handoffs", "topic", "answer"])
def test_wrong_faq_rejected(field):
    case, result, tree = tech_case()
    assert assess(case, result, tree)["passed"]
    spans = tree["child_runs"]
    if field == "decisions":
        spans[2]["name"] = "billing"
        spans[2]["outputs"]["action"] = "faq_discount"
    elif field == "handoffs":
        spans[1]["outputs"]["target"] = "billing"
    elif field == "topic":
        spans[3]["outputs"]["topic"] = "промокод"
    else:
        result["answer"] = "Введіть промокод."
    report = assess(case, result, tree)
    assert not report["passed"] and not report["checks"][field]


@pytest.mark.parametrize("engine", ["langgraph", "crewai"])
def test_approval_must_precede_refund(engine):
    evidence = Path(__file__).parent / "evidence"
    tree = json.loads((evidence / f"{engine}.json").read_text(encoding="utf-8"))
    result = json.loads((evidence / "comparison.json").read_text(encoding="utf-8"))["runs"][engine]
    assert assess(APPROVE, result, tree)["passed"]
    spans = tree["child_runs"]
    decision = next(s for s in spans if s["name"] == "hitl.operator")
    spans.remove(decision)
    spans.insert(-1, decision)
    report = assess(APPROVE, result, tree)
    assert not report["passed"] and not report["checks"]["approval_order"]
