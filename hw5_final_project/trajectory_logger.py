"""Розширення журналу ДЗ 1. Події серіалізуються разом зі станом графа."""

from contextlib import contextmanager

from hw1_react_agent.logger import TrajectoryLogger as BaseLogger
from .guardrails import sanitize


class TrajectoryLogger(BaseLogger):
    @contextmanager
    def record(self, agent, node, inputs):
        with self.step(len(self.events) + 1, node, sanitize(inputs)) as event:
            event["agent_name"] = agent
            yield event
            event["output"] = sanitize(event["output"])
            event["tool_calls"] = sanitize(event["tool_calls"])
