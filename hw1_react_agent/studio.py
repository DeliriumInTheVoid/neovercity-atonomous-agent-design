"""Interactive Studio entry point for the homework ReAct graph."""

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .agent import AgentState, build_graph, create_chat_model
from .logger import TrajectoryLogger
from .safety import SafetyLimits


def _initialize_run(_state: MessagesState) -> dict[str, int | None]:
    return {"step_count": 0, "stop_reason": None}


def make_graph() -> CompiledStateGraph:
    """Build a fresh graph for each Studio run."""
    # Agent Server enforces one deadline for the entire Studio run.
    limits = SafetyLimits(timeout_seconds=None)
    trace = TrajectoryLogger("LangSmith Studio")
    react_graph = build_graph(create_chat_model(limits=limits), limits, trace)

    builder = StateGraph(AgentState, input_schema=MessagesState)
    builder.add_node("initialize_run", _initialize_run)
    builder.add_node("react_agent", react_graph)
    builder.add_edge(START, "initialize_run")
    builder.add_edge("initialize_run", "react_agent")
    builder.add_edge("react_agent", END)
    return builder.compile()
