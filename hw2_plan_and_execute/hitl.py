"""Підтвердження запису в навчальний журнал бронювань."""

from pathlib import Path

from langgraph.types import interrupt

from .schemas import Approval, BookingInput
from .tools import booking_tool


def previous_booking(details: BookingInput, results: list[dict]) -> str | None:
    """Порівнюємо зі збереженими параметрами з урахуванням редагувань оператора."""
    args = details.model_dump(mode="json")
    for observation in results:
        result = observation["result"]
        if result["status"] == "simulated_booking" and result["details"] == args:
            return result["booking_id"]
    return None


def confirm_booking(details: BookingInput, results: list[dict]) -> Approval:
    request = {
        "action": "book_stay",
        "args": details.model_dump(mode="json"),
        "message": "Підтвердьте, відхиліть або відредагуйте запис навчального бронювання.",
        "effect": "Створюється запис у локальному журналі. Звернень до готелю та оплати немає.",
    }
    if existing := previous_booking(details, results):
        request["duplicate_of"] = existing
        request["message"] = "Таке бронювання вже є. Для окремого ідентичного запису підтвердьте allow_duplicate."
    return interrupt(request, response_schema=Approval)


def execute_booking(
    approval: Approval, details: BookingInput, results: list[dict], path: Path, operation_id: str,
) -> dict:
    """Виконуємо лише рішення, яке вже потрапило до checkpoint."""
    if approval.decision == "reject":
        return {"status": "rejected", "decision": "reject", "reason": approval.reason}
    effective_details = approval.args if approval.decision == "edit" else details
    existing = previous_booking(effective_details, results)
    if existing and not approval.allow_duplicate:
        return {
            "status": "duplicate", "duplicate_of": existing, "decision": approval.decision,
            "details": effective_details.model_dump(mode="json"), "message": "Повторний запис пропущено.",
        }
    result = booking_tool(path, operation_id).invoke(effective_details.model_dump())
    if existing:
        result["duplicate_of"] = existing
    return {**result, "decision": approval.decision}


def booking_summary(results: list[dict]) -> str:
    """Відмова стосується лише поточного запиту. Попередні записи залишаються чинними."""
    lines = []
    for item in results:
        if item["call"]["tool"] != "book_stay":
            continue
        result = item["result"]
        stay = result.get("details", item["call"]["args"])
        description = (
            f"{stay['hotel']}, заїзд {stay['check_in']}, ночей — {stay['nights']}, "
            f"сума — {stay['total_eur']:.2f} EUR."
        )
        if result["status"] == "simulated_booking":
            lines.append(f"Записано навчальне бронювання {description} ID {result['booking_id']}.")
        elif result["status"] == "rejected":
            reason = f" Причина — {result['reason']}" if result.get("reason") else ""
            lines.append(f"Відхилено бронювання {description}{reason}")
        elif result["status"] == "duplicate":
            lines.append(f"Повторне бронювання пропущено. {description}")
        else:
            lines.append(f"Помилка бронювання {description} {result['message']}")
    return "\n".join(lines)
