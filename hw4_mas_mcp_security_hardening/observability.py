"""Локальні дерева й вибіркове надсилання очищених подій до LangSmith."""

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from langsmith.run_trees import RunTree

PROJECT = "hw4-ecommerce"


def publish(root: RunTree):
    """Надсилаємо готове дерево з часом завершення, результатами та зв'язками між подіями."""
    root.post(exclude_child_runs=False)
    root.client.flush(timeout=15)


class Trace:
    def __init__(self, framework: str, model: str):
        self.root = RunTree(name=f"hw4.{framework}", run_type="chain", inputs={"model": model},
                            project_name=PROJECT)
        self.parent = self.root
        self.tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    @contextmanager
    def span(self, name: str, kind: str = "chain", **inputs):
        parent = self.parent
        run = parent.create_child(name, run_type=kind, inputs=inputs)
        self.parent = run
        outputs = {}
        try:
            yield outputs
        except Exception as exc:
            run.end(error=type(exc).__name__)
            raise
        else:
            run.end(outputs=outputs)
        finally:
            self.parent = parent

    def save(self, path: Path, status: str):
        self.root.end(outputs={"status": status, "usage_metadata": self.tokens})

        def fragment(run):
            keys = ("name", "run_type", "id", "trace_id", "parent_run_id", "start_time",
                    "end_time", "inputs", "outputs", "error")
            return {**{k: getattr(run, k) for k in keys},
                    "child_runs": [fragment(child) for child in run.child_runs]}

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fragment(self.root), default=str, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        if os.getenv("HW4_LANGSMITH", "").lower() not in {"1", "true"}:
            return
        if not os.getenv("LANGSMITH_API_KEY"):
            print("LangSmith пропущено. Задайте LANGSMITH_API_KEY. Локальну трасу збережено.", file=sys.stderr)
            return
        try:
            publish(self.root)
        except Exception as exc:
            # Помилка телеметрії після запису квитанції не повинна спонукати до повторного повернення.
            print(f"LangSmith — {type(exc).__name__}. Локальну трасу збережено.", file=sys.stderr)
        else:
            print(f"LangSmith · {PROJECT} · trace_id={self.root.trace_id}", file=sys.stderr)
