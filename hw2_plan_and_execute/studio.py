"""Точка входу ДЗ 2 для LangGraph Studio."""

from .knowledge import KnowledgeBase
from .plan_execute import build_graph
from .settings import RUNTIME_DIR


def make_graph():
    # У Studio checkpointer надає Agent Server. CLI використовує окремий файл SqliteSaver.
    return build_graph(
        None, KnowledgeBase(), RUNTIME_DIR / "studio_bookings.db",
    ).compile()
