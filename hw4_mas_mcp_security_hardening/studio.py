"""Точка входу ДЗ №4 для LangGraph Studio."""

from .graph import build_graph
from .model import Model
from .observability import Trace
from .support import Support


def make_graph(config=None):
    # Agent Server відновлює стан і передає той самий thread_id після обох пауз.
    # Кожен потік має окрему копію навчального магазину, незалежну від CLI.
    thread = (config or {}).get("configurable", {}).get("thread_id")
    shop = f"studio-{thread}" if thread else "studio"
    model = Model()
    return build_graph(Support(model, Trace("langgraph", model.name), shop=shop))
