"""Регресійні перевірки графа з файловим checkpoint і керованими відповідями моделі."""

import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .__main__ import open_graph, run_session
from .demo import BOOKING, BUDAPEST, SZEGED, run_phase
from .hitl import confirm_booking, execute_booking
from .plan_execute import TripState
from .schemas import Approval
from .settings import RUNTIME_DIR


def plan(calls, *, question=None):
    return {
        "goal": "Підготувати подорож", "steps": [step(call) for call in calls],
        "next_call": calls[0] if calls else None, "clarification": question,
    }


def step(call):
    return {"purpose": "Виконати крок подорожі", "tool": call["tool"]}


def stay(name):
    return {"tool": "book_stay", "args": {**BOOKING, "hotel": name}}


def decision(action="finish", *, call=None, answer=None, question=None):
    return {
        "action": action, "reason": "Результат перевірено",
        "steps": [step(call)] if action == "replan" else [], "next_call": call,
        "answer": answer, "clarification": question,
    }


class GraphTest(unittest.TestCase):
    def setUp(self):
        RUNTIME_DIR.mkdir(exist_ok=True)
        folder = self.enterContext(TemporaryDirectory(dir=RUNTIME_DIR))
        self.db = Path(folder) / "agent_state.db"
        self.responses = []
        self.prompts = []
        self.model = Mock()

        def structured(schema, **kwargs):
            def invoke(messages):
                self.prompts.append(messages)
                return schema.model_validate(self.responses.pop(0))
            return Mock(invoke=invoke)

        self.model.with_structured_output.side_effect = structured
        self.search = Mock()
        self.search.invoke.side_effect = lambda args: {
            "status": "ok", "provider": "SearXNG", "query": args["query"],
            "sources": [{"title": "Звіт оператора", "snippet": "Роботи на M5.", "url": "https://example.org/traffic"}],
        }
        self.route = Mock()
        self.route.invoke.return_value = {
            "status": "ok", "source": "openrouteservice", "distance_km": 170.69, "duration_minutes": 114.2,
            "waypoints": [BUDAPEST, SZEGED], "countries": ["HU"], "border_crossings": [],
        }
        self.knowledge = Mock()
        self.knowledge.invoke.return_value = {
            "status": "ok", "provider": "Qdrant",
            "documents": [
                {"title": "Insurance", "text": "Check insurance abroad.", "source": "https://example.org/policy"},
                {"title": "Parking", "text": "Book a parking spot.", "source": "https://example.org/parking"},
            ],
        }
        self.enterContext(patch("hw2_plan_and_execute.plan_execute.read_only_tools", return_value={
            "search_web": self.search, "plan_route": self.route, "search_knowledge": self.knowledge,
        }))
        self.graph = self.enterContext(open_graph(self.db, model=self.model))

    def run_trip(self, thread="trip", **kwargs):
        return run_session(self.graph, thread, **kwargs)

    def respond(self, session, decision, *, pause=False, **kwargs):
        return self.run_trip(
            thread=session["thread_id"], resume=True, interrupt_id=session["interrupts"][0]["id"],
            approval=Approval(decision=decision, **kwargs), pause=pause,
        )

    def ledger(self):
        with closing(sqlite3.connect(self.db.with_suffix(".bookings.db"))) as connection:
            return {key: json.loads(details) for key, details in connection.execute("SELECT id, details FROM bookings")}

    def test_retry_saved_decision_after_reopening_database(self):
        for choice, details in [("approve", stay("Alpha")["args"]), ("edit", stay("Edited")["args"])]:
            with self.subTest(choice=choice):
                self.responses.extend([plan([stay("Alpha")]), decision(answer="Готово.")])
                start = self.run_trip(thread=choice, query="Забронюй номер")
                with patch("hw2_plan_and_execute.hitl.booking_tool", side_effect=sqlite3.OperationalError("locked")):
                    with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                        self.respond(start, choice, args=details if choice == "edit" else None)

                with open_graph(self.db, model=self.model) as reopened:
                    pending = run_session(reopened, choice)
                    self.assertEqual((pending["status"], pending["interrupts"]), ("booking_pending", []))
                    self.assertEqual(pending["booking_decision"]["decision"], choice)
                    self.assertEqual(pending["booking_decision"]["details"], details)
                    self.assertEqual(pending["current_step"], 0)
                    with self.assertRaisesRegex(ValueError, "вже збережено"):
                        run_session(reopened, choice, resume=True, interrupt_id=start["interrupts"][0]["id"],
                                    approval=Approval(decision="reject"))
                    self.assertEqual(run_session(reopened, choice), pending)
                    paused = run_session(reopened, choice, resume=True, pause=True)
                    self.assertEqual((paused["current_step"], paused["next_nodes"]), (1, ["replanner"]))
                    self.assertIsNone(paused["booking_decision"])
                    end = run_session(reopened, choice, resume=True)
                    recorded = end["results"][0]["result"]
                    self.assertEqual((recorded["decision"], recorded["details"]), (choice, details))
                    self.assertEqual(self.ledger()[recorded["booking_id"]], details)
        self.assertEqual(len(self.ledger()), 2)

    def test_retry_after_commit_does_not_duplicate_the_write(self):
        def fail_after_write(*args):
            execute_booking(*args)
            raise RuntimeError("збій після запису")

        self.responses.extend([plan([stay("Alpha")]), decision(answer="Готово.")])
        start = self.run_trip(query="Забронюй номер")
        with patch("hw2_plan_and_execute.plan_execute.execute_booking", side_effect=fail_after_write):
            with self.assertRaisesRegex(RuntimeError, "збій"):
                self.respond(start, "approve")
        before = self.ledger()
        self.assertEqual(len(before), 1)
        self.assertEqual(self.run_trip()["status"], "booking_pending")
        end = self.run_trip(resume=True)
        self.assertEqual(list(before), [end["results"][0]["result"]["booking_id"]])
        self.assertEqual(self.ledger(), before)

    def test_replayed_old_resume_cannot_be_overwritten(self):
        def fail_before_checkpoint(*args):
            confirm_booking(*args)
            raise RuntimeError("збій до checkpoint")

        self.responses.extend([plan([stay("Alpha")]), decision(answer="Готово.")])
        start = self.run_trip(query="Забронюй номер")
        with patch("hw2_plan_and_execute.plan_execute.confirm_booking", side_effect=fail_before_checkpoint):
            with self.assertRaisesRegex(RuntimeError, "збій"):
                self.respond(start, "approve")
        self.assertEqual(self.run_trip()["status"], "booking_pending")
        with self.assertRaisesRegex(ValueError, "вже збережено"):
            self.respond(start, "reject")
        self.assertFalse(self.db.with_suffix(".bookings.db").exists())
        self.assertEqual(self.run_trip(resume=True)["status"], "finished")
        self.assertEqual(len(self.ledger()), 1)

    def test_edited_booking_does_not_block_original_and_pause_follows_write(self):
        first = stay("Alpha")
        self.responses.extend([plan([first, first]), decision("continue", call=first), decision(answer="Готово.")])
        start = self.run_trip(query="Забронюй два номери")
        paused = self.respond(start, "edit", args=stay("Bravo")["args"], pause=True)
        self.assertEqual((paused["status"], paused["current_step"], paused["next_nodes"]), ("paused", 1, ["replanner"]))
        self.assertEqual(len(self.ledger()), 1)
        following = self.run_trip(resume=True)
        self.assertNotIn("duplicate_of", following["interrupts"][0])
        end = self.respond(following, "approve")
        self.assertEqual({d["hotel"] for d in self.ledger().values()}, {"Alpha", "Bravo"})
        self.assertIn("Bravo", end["answer"])
        self.assertIn("Alpha", end["answer"])

    def test_duplicate_matches_effective_details_and_requires_explicit_permission(self):
        a, b = stay("Alpha"), stay("Bravo")
        for thread, second, allow in [("repeat", b, False), ("edit-again", a, False), ("two-rooms", b, True)]:
            with self.subTest(thread=thread):
                self.responses.extend([plan([a, second]), decision("continue", call=second), decision(answer="Готово.")])
                start = self.run_trip(thread=thread, query="Забронюй два номери")
                following = self.respond(start, "edit", args=b["args"])
                original = following["results"][0]["result"]["booking_id"]
                if second == b:
                    self.assertEqual(following["interrupts"][0]["duplicate_of"], original)
                    end = self.respond(following, "approve", allow_duplicate=allow)
                else:
                    end = self.respond(following, "edit", args=b["args"])
                result = end["results"][1]["result"]
                self.assertEqual(result["duplicate_of"], original)
                self.assertEqual(result["status"], "simulated_booking" if allow else "duplicate")
                if not allow:
                    self.assertIn("пропущено", end["answer"])
                ids = [key for key in self.ledger() if key.startswith(start["run_id"])]
                self.assertEqual(len(ids), 2 if allow else 1)

    def test_repaired_plan_and_separate_approvals(self):
        first, second = stay("Alpha"), stay("Bravo")
        self.responses.extend([plan([first, second], question="Погоджуєтеся?"), plan([first, second]),
                               decision("continue", call=second)])
        start = self.run_trip(query="Забронюй два номери")
        self.assertIn("clarification=null", self.prompts[1][-1]["content"])
        first_id = start["interrupts"][0]["id"]
        approve = Approval(decision="approve")
        with self.assertRaisesRegex(ValueError, "interrupt-id"):
            self.run_trip(resume=True, approval=approve)
        following = self.run_trip(resume=True, interrupt_id=first_id, approval=approve)
        second_id = following["interrupts"][0]["id"]
        self.assertNotEqual(first_id, second_id)
        with self.assertRaisesRegex(ValueError, "interrupt-id"):
            self.run_trip(resume=True, interrupt_id=first_id, approval=approve)
        self.assertEqual(self.run_trip()["interrupts"], following["interrupts"])
        end = self.respond(following, "reject", reason="Зміна планів")
        self.assertTrue(end["completed"])
        self.assertEqual(end["status"], "rejected")
        self.assertEqual(list(self.ledger().values()), [first["args"]])
        self.assertIn("Записано навчальне бронювання Alpha", end["answer"])
        self.assertIn("Відхилено бронювання Bravo", end["answer"])
        self.assertIn("Зміна планів", end["answer"])
        self.assertEqual(end["messages"][-1]["content"], end["answer"])

    def test_bounded_repair(self):
        bad = plan([], question=None)
        self.responses.extend([bad, bad])
        with self.assertRaisesRegex(ValueError, "двічі"):
            self.run_trip(query="Підготуй маршрут")
        self.assertEqual(len(self.prompts), 2)
        self.assertFalse(self.db.with_suffix(".bookings.db").exists())

    def test_clarification_preserves_dialogue_and_executed_steps(self):
        call = {"tool": "search_web", "args": {"query": "Budapest"}}
        self.responses.extend([plan([], question="Яке місто?"), plan([call]),
                               decision(question="Який місяць?"), decision(answer="Дані зібрано.")])
        with self.assertRaises(ValueError):
            self.run_trip(query=" ")
        start = self.run_trip(query="Підготуй поїздку")
        first = start["interrupts"][0]["id"]
        with self.assertRaises(ValueError):
            self.run_trip(resume=True, interrupt_id=first, reply="  ")
        middle = self.run_trip(resume=True, interrupt_id=first, reply="Budapest")
        self.assertEqual(middle["run_id"], start["run_id"])
        self.assertEqual((middle["status"], middle["current_step"], middle["completed"]), ("clarification", 1, False))
        end = self.run_trip(resume=True, interrupt_id=middle["interrupts"][0]["id"], reply="Червень")
        self.assertEqual([m["content"] for m in end["messages"]], [
            "Підготуй поїздку", "Яке місто?", "Budapest", "Який місяць?", "Червень", "Дані зібрано.",
        ])
        self.assertEqual(self.prompts[1][1:], end["messages"][:3])
        self.assertEqual(json.loads(self.prompts[-1][-1]["content"])["messages"], end["messages"][:-1])
        self.assertTrue(end["completed"])
        self.search.invoke.assert_called_once()

    def test_old_terminal_clarification_accepts_reply(self):
        legacy = StateGraph(TripState)
        legacy.add_node("planner", lambda _: {
            "run_id": "old-run", "goal": "Подорож", "plan": [], "pending": [], "results": [], "decisions": [],
            "status": "clarification", "answer": "Яке місто?",
        })
        legacy.add_edge(START, "planner")
        legacy.add_edge("planner", END)
        with SqliteSaver.from_conn_string(str(self.db)) as saver:
            legacy.compile(checkpointer=saver).invoke({"query": "Знайди місто"}, {"configurable": {"thread_id": "old"}})
        old = self.run_trip(thread="old")
        self.assertEqual(old["next_nodes"], [])
        self.responses.extend([plan([{"tool": "search_web", "args": {"query": "Budapest"}}]), decision(answer="Готово.")])
        end = self.run_trip(thread="old", resume=True, interrupt_id=old["interrupts"][0]["id"], reply="Budapest")
        self.assertEqual((end["status"], end["run_id"]), ("finished", "old-run"))
        self.assertEqual([m["content"] for m in end["messages"]], ["Знайди місто", "Яке місто?", "Budapest", "Готово."])

    def test_tenth_step_can_finish_but_eleventh_cannot_run(self):
        calls = [{"tool": "search_web", "args": {"query": f"City {i}"}} for i in range(11)]
        for status, final in [("finished", decision(answer="Зібрано десять результатів.")),
                              ("step_limit", decision("replan", call=calls[10]))]:
            with self.subTest(status=status):
                self.responses.extend([plan(calls[:1]), *(decision("replan", call=c) for c in calls[1:10]), final])
                end = self.run_trip(thread=status, query="Перевір десять міст")
                self.assertEqual(end["status"], status)
                self.assertEqual(end["current_step"], 10)
                self.assertEqual(len(end["results"]), 10)
                if status == "finished":
                    self.assertEqual(end["answer"], final["answer"])
        self.assertEqual(self.search.invoke.call_count, 20)

    def test_route_attribution_uses_only_returned_evidence(self):
        route = {"tool": "plan_route", "args": {"origin": BUDAPEST, "destination": SZEGED}}
        web = {"tool": "search_web", "args": {"query": "Road closures"}}
        final = decision(answer="За даними ORS, M5 перекрита. https://invented.example")
        final["web_sources"] = ["https://invented.example", "https://example.org/traffic"]
        self.responses.extend([plan([route, web]), decision("continue", call=web), final])
        end = self.run_trip(query="Розрахуй маршрут і перевір ремонт")
        metrics, search = end["answer"].split("\n\n")
        self.assertIn("170.69", metrics)
        self.assertNotIn("M5", metrics)
        self.assertIn("Роботи на M5.", search)
        self.assertIn("https://example.org/traffic", search)
        self.assertNotIn("invented.example", end["answer"])
        self.responses.extend([plan([route, web]), decision("continue", call=web), {**final, "web_sources": []}])
        unknown = self.run_trip(thread="unknown", query="Чи підтверджено перекриття?")
        self.assertIn("немає підтвердження", unknown["answer"])
        self.assertNotIn("M5", unknown["answer"])

    def test_route_and_rag_retain_conclusions_but_not_raw_documents_or_fake_metrics(self):
        route = {"tool": "plan_route", "args": {"origin": BUDAPEST, "destination": SZEGED}}
        guide = {"tool": "search_knowledge", "args": {"query": "Green Card insurance"}}
        summary = (
            "Поїздка вкладається у 120 хвилин — залишок приблизно 5,8 хв. "
            "Уточніть у страховика покриття для кожної країни. "
            "За даними ORS, M5 перекрита. Довжина маршруту 999 км. "
            "До ліміту залишиться 35 хв. https://invented.example\nДжерело довідки: https://example.org/policy"
        )
        self.responses.extend([plan([guide, route]), decision("continue", call=route), decision(answer=summary)])
        end = self.run_trip(query="Чи вкладається маршрут у 120 хв? Дайте пораду щодо страхування.")
        answer = end["answer"]
        for expected in ("вкладається у 120 хвилин", "5,8 хв", "Уточніть у страховика", "170.69", "114.2"):
            self.assertIn(expected, answer)
        self.assertEqual(answer.count("https://example.org/policy"), 1)
        for unexpected in ("Check insurance", "parking", "invented", "999", "35 хв", "M5", "Джерело довідки:"):
            self.assertNotIn(unexpected, answer)
        self.assertEqual(end["messages"][-1]["content"], answer)

    def test_route_with_partial_rejection_reports_edited_details_once(self):
        route = {"tool": "plan_route", "args": {"origin": BUDAPEST, "destination": SZEGED}}
        a, b = stay("Alpha"), stay("Bravo")
        self.responses.extend([plan([route, a, b]), decision("continue", call=a), decision("continue", call=b)])
        start = self.run_trip(query="Маршрут і два номери")
        following = self.respond(start, "edit", args=stay("Delta")["args"])
        end = self.respond(following, "reject")
        self.assertEqual(end["answer"].count("Delta"), 1)
        self.assertNotIn("Alpha", end["answer"])
        self.assertIn("Відхилено бронювання Bravo", end["answer"])
        self.assertIn("170.69", end["answer"])


class DemoTest(unittest.TestCase):
    def test_demo_needs_no_local_map_files(self):
        def search_knowledge(self, query):
            """Тестова довідка для автономної перевірки відновлення."""
            docs = [{"id": name, "source": f"https://example.org/{name}"} for name in ("motor-insurance", "a", "b")]
            return {"status": "ok", "documents": docs, "collection_size": 10, "query": query}

        RUNTIME_DIR.mkdir(exist_ok=True)
        with (
            TemporaryDirectory(dir=RUNTIME_DIR) as folder,
            patch("hw2_plan_and_execute.routing.BORDERS_DIR", Path(folder) / "missing"),
            patch("hw2_plan_and_execute.knowledge.KnowledgeBase.search_knowledge", search_knowledge),
        ):
            before = run_phase(Path(folder), "before")
            after = run_phase(Path(folder), "after")
            self.assertEqual(before["route"], after["restored"])
            self.assertEqual(after["route"]["results"][1]["result"]["countries"], ["HU"])
            self.assertEqual(after["booking_writes"], 2)
