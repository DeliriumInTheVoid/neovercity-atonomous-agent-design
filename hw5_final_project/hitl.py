"""Рішення оператора фіксується окремим checkpoint до виконання MCP."""

from langgraph.types import Command
from hw2_plan_and_execute.hitl import confirm_booking
from hw2_plan_and_execute.schemas import Approval, BookingInput

from .guardrails import sanitize, tool_guardrail


def approval_gate(state):
    if state["next_call"]["tool"] != "book_stay" or not tool_guardrail(state["current_agent"], "book_stay"):
        raise ValueError("Заборонена дія.")
    details = BookingInput.model_validate(state["next_call"]["args"])
    decision = Approval.model_validate(confirm_booking(details, state["results"]))
    args = decision.model_dump(mode="json")
    if sanitize(args) != args:
        raise ValueError("Приберіть особисті дані.")
    return {"booking_decision": args, "pending_approval": False}


def resume(decision, args=None, *, interrupt_id=None):
    reply = Approval(decision=decision, args=args).model_dump(mode="json")
    if sanitize(reply) != reply:
        raise ValueError("Приберіть особисті дані.")
    if not interrupt_id:
        raise ValueError("Вкажіть ID переглянутої пропозиції.")
    return Command(resume={interrupt_id: reply})


def demo():
    from .evals import run_case, SCENARIOS
    from .mas_langgraph import open_graph
    with open_graph() as graph:
        for scenario in SCENARIOS:
            if scenario.decision:
                print(run_case(graph, scenario)[0])


if __name__ == "__main__":
    demo()
