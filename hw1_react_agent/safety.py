"""Ліміти циклу та виявлення послідовних повторів."""

import json
import math
import sys
from dataclasses import dataclass
from typing import Self

from .constants import DEFAULT_MAX_REPEATS, DEFAULT_MAX_STEPS, DEFAULT_RUN_TIMEOUT_SECONDS


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    max_steps: int = DEFAULT_MAX_STEPS
    timeout_seconds: float | None = DEFAULT_RUN_TIMEOUT_SECONDS
    max_repeats: int = DEFAULT_MAX_REPEATS

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps має бути не меншим за 1.")
        timeout = self.timeout_seconds
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout_seconds має бути додатним скінченним числом або None.")
        if self.max_repeats < 2:
            raise ValueError("max_repeats має бути не меншим за 2.")

    @classmethod
    def for_launch(cls, *, debug: bool = False) -> Self:
        """Дозволяє зупинки на точках зупину без тайм-ауту."""
        if debug or sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None:
            return cls(timeout_seconds=None)
        return cls()


class LoopDetector:
    """Рахує однакові виклики поспіль незалежно від порядку ключів JSON."""

    def __init__(self, max_repeats: int) -> None:
        self.max_repeats = max_repeats
        self.previous: tuple[str, str] | None = None
        self.repeats = 0

    def observe(self, name: str, args: dict) -> bool:
        signature = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
        self.repeats = self.repeats + 1 if signature == self.previous else 1
        self.previous = signature
        return self.repeats >= self.max_repeats
