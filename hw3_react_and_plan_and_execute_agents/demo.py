"""Жива демонстрація. Кожна команда CLI стартує в окремому процесі."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from uuid import uuid4

from .session import save_trace
from .settings import RUNTIME, create_model


QUESTION = ("Знайди 3 найкращих варіанти бездротових навушників до 3000 грн: порівняй ціни, "
            "перевір наявність, порахуй повну вартість з доставкою до Львова, запропонуй оптимальний вибір.")


def main():
    folder = RUNTIME / f"demo-{uuid4().hex[:8]}"
    path = folder / "trajectory.json"
    report = {
        "model": create_model().model_name, "provider": os.getenv("HW3_PROVIDER", "local"),
        "rag": "ChromaDB HTTP", "simulated": True, "separate_cli_processes": True, "runs": {},
    }
    print(path, flush=True)

    def run(label, thread, *args):
        process = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", __package__, "--dir", str(folder),
             "--thread", thread, "--json", *args],
            capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        if process.returncode:
            raise RuntimeError(process.stderr[-1500:])
        result = json.loads(process.stdout)
        if args[0] == "state":
            result = {k: result[k] for k in ("command", "thread_id", "run_id", "status", "next", "history_size", "proposal")}
        report["runs"][label] = result
        save_trace(path, report)
        print(label, result["status"], result.get("elapsed_s"), flush=True)
        return result

    def order(thread, offers, action):
        product = offers[0]
        query = (f"Замов {product['product_id']}, кількість 1, адреса «Львів, Тестове відділення 7», "
                 "оплата при отриманні (cod). Промокод SOUND10.")
        paused = run(action + "_pause", thread, "ask", query, "--mode", thread)
        restored = run(action + "_state", thread, "state")
        assert restored["next"] == ["place_order"] and restored["proposal"] == paused["proposal"]
        assert restored["history_size"] == 1
        proposal = restored["proposal"]
        assert proposal["product_id"] == product["product_id"] and proposal["store"] == "Audio"
        assert proposal["quantity"] == 1 and proposal["payment_method"] == "cod"
        assert proposal["address"] == "Львів, Тестове відділення 7"
        assert proposal["total_uah"] == 2590 - 259 + 80
        assert restored["run_id"] == paused["run_id"]
        done = run(action, thread, action, restored["run_id"])
        assert done["status"] == ("simulated_order" if action == "approve" else "rejected")
        return done["run_id"]

    comparison = []
    for mode in ("react", "plan"):
        result = run(mode, mode, "ask", QUESTION, "--mode", mode)
        assert result["status"] == "finished"
        offers = result["offers"]
        assert [(o["product_id"], o["store"], o["total_uah"]) for o in offers] == [
            ("HP-101", "Audio", 2670), ("HP-103", "City", 2370), ("HP-102", "Bit", 1970)
        ]
        assert all(o["stock"] > 0 and o["city"] == "Львів" and o["wireless"] for o in offers)
        events = result["events"]
        tools = [e["name"] for e in events if e["node"] == "tools" and e["result"]["status"] == "ok"]
        assert {"product_search", "price_compare", "stock_check", "shipping_cost"} <= set(tools)
        assert "search_knowledge" not in tools
        comparison.append({
            "mode": mode, "elapsed_s": result["elapsed_s"],
            "react_turns": sum(e["node"] == "llm" for e in events),
            "plan_steps": sum(e["node"] == "executor" for e in events),
            "tools": tools, "products": [o["product_id"] for o in offers],
        })
    report["comparison"] = comparison
    rag = run("knowledge", "guide", "ask", "Поясни, як працює активне шумозаглушення ANC у навушниках і чи прибирає воно голоси.", "--mode", "react")
    assert any(e.get("name") == "search_knowledge" and e["result"]["status"] == "ok"
               and e["result"]["data"]["documents"][0]["id"] == "audio-anc" for e in rag["events"])
    discount = run("discount", "promo", "ask", "Яка знижка за промокодом SOUND10 на товар за 2590 грн?", "--mode", "react")
    assert any(e.get("name") == "discount_calculator" and e["result"]["data"]["final_uah"] == 2331
               for e in discount["events"])
    order("react", report["runs"]["react"]["offers"], "reject")
    assert not (folder / "orders.db").exists()
    approved_id = order("plan", report["runs"]["plan"]["offers"], "approve")
    with closing(sqlite3.connect(folder / "orders.db")) as db:
        rows = db.execute("SELECT request_id, build FROM orders").fetchall()
        assert len(rows) == 1 and rows[0][0] == approved_id
        assert json.loads(rows[0][1]) == report["runs"]["approve"]["proposal"]
        report["sqlite"] = {"orders_after_reject": 0, "orders_after_approve": 1, "order_id": approved_id,
                            "integrity_check": db.execute("PRAGMA integrity_check").fetchone()[0]}
    save_trace(path, report)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
