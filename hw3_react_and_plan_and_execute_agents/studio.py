"""Точка входу ДЗ №3 для LangGraph Studio."""

from .knowledge import KnowledgeBase
from .plan_execute import build_graph
from .settings import RUNTIME, create_model


def make_graph():
    # Контрольні точки надає Agent Server. Навчальні замовлення Studio відокремлено від CLI.
    RUNTIME.mkdir(parents=True, exist_ok=True)
    return build_graph(create_model(), KnowledgeBase(), RUNTIME / "studio_orders.db", None, studio=True)
