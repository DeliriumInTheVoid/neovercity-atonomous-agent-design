"""Контракти моделі, інструментів і підтвердження."""

from datetime import date
from typing import Annotated, Literal, Self

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class KnowledgeInput(Input):
    query: str = Field(min_length=3, max_length=240, description="Довідкове питання англійською для векторного пошуку.")


class WebInput(Input):
    query: str = Field(min_length=3, max_length=240, description="Одне питання, актуальне правило або населений пункт.")
    language: str = Field(default="auto", pattern=r"^(?:auto|[a-z]{2,3}(?:-[A-Z]{2})?)$")
    mode: Literal["web", "coordinates"] = Field(default="web", description="Для координат міста використай coordinates.")


class Place(Input):
    label: str = Field(min_length=2, max_length=100, description="Назва міста або точки маршруту.")
    longitude: float = Field(ge=-180, le=180, description="Довгота WGS 84.")
    latitude: float = Field(ge=-90, le=90, description="Широта WGS 84.")


class RouteInput(Input):
    origin: Place
    destination: Place
    via: list[Place] = Field(default_factory=list, max_length=8, description="Відомі проміжні точки в порядку руху.")

    @model_validator(mode="after")
    def distinct_adjacent_points(self) -> Self:
        points = [self.origin, *self.via, self.destination]
        for first, second in zip(points, points[1:]):
            if (first.longitude, first.latitude) == (second.longitude, second.latitude):
                raise ValueError("Сусідні точки маршруту мають різнитися.")
        return self


class BookingInput(Input):
    hotel: str = Field(min_length=2, max_length=120, description="Готель або житло, явно вказані водієм.")
    check_in: date = Field(description="Дата заїзду у форматі YYYY-MM-DD.")
    nights: int = Field(ge=1, le=30, description="Кількість ночей.")
    total_eur: float = Field(gt=0, le=50000, multiple_of=0.01, description="Загальна сума в євро.")


class KnowledgeCall(Input):
    tool: Literal["search_knowledge"]
    args: KnowledgeInput


class WebCall(Input):
    tool: Literal["search_web"]
    args: WebInput


class RouteCall(Input):
    tool: Literal["plan_route"]
    args: RouteInput


class BookingCall(Input):
    tool: Literal["book_stay"]
    args: BookingInput


ToolName = Literal["search_knowledge", "search_web", "plan_route", "book_stay"]
ToolCall = Annotated[KnowledgeCall | WebCall | RouteCall | BookingCall, Field(discriminator="tool")]


class Step(Input):
    purpose: str = Field(min_length=3, max_length=200, description="Конкретна ціль кроку українською.")
    tool: ToolName


class Plan(Input):
    goal: str = Field(min_length=3, max_length=300, description="Мета поїздки або запиту українською.")
    steps: list[Step] = Field(max_length=6, description="Повний послідовний план. Порожній лише для уточнення.")
    next_call: ToolCall | None = Field(description="Підготовлений виклик для першого кроку.")
    clarification: str | None = Field(description="Одне запитання водієві, якщо почати виконання неможливо.")

    @model_validator(mode="after")
    def first_step(self) -> Self:
        if self.steps:
            if self.clarification is not None:
                raise ValueError("Для плану з кроками передай clarification=null. Погодження book_stay запитає executor.")
            if self.next_call is None or self.next_call.tool != self.steps[0].tool:
                raise ValueError("Перший крок і його виклик мають збігатися.")
        elif self.next_call is not None or not self.clarification or not self.clarification.strip():
            raise ValueError("Для плану без кроків потрібне уточнення.")
        return self


class ReplanDecision(Input):
    action: Literal["continue", "replan", "finish"] = Field(description="Зберегти, замінити решту плану або завершити.")
    reason: str = Field(min_length=3, max_length=300, description="Пояснення рішення українською.")
    updated_steps: list[Step] = Field(
        default_factory=list, max_length=6, validation_alias=AliasChoices("updated_steps", "steps"),
        description="Нові кроки для replan. Для continue та finish передай [].",
    )
    next_call: ToolCall | None = Field(description="Виклик наступного кроку, або null для finish.")
    answer: str | None = Field(description="Підсумкова відповідь для finish, або null, якщо потрібне уточнення.")
    clarification: str | None = Field(default=None, min_length=1, description="Питання про відсутні дані для finish замість answer.")
    web_sources: list[str] | None = Field(default=None, description="Для підсумку маршруту: точні URL релевантних результатів вебпошуку. [] якщо підтвердження немає.")

    @property
    def steps(self) -> list[Step]:
        """Попередня назва поля в клієнтах ДЗ."""
        return self.updated_steps

    @model_validator(mode="after")
    def decision_fields(self) -> Self:
        if self.action == "finish":
            valid = not self.updated_steps and self.next_call is None and (
                bool(self.answer) != bool(self.clarification)
            )
        elif self.action == "replan":
            valid = bool(self.updated_steps) and self.next_call is not None and self.next_call.tool == self.updated_steps[0].tool
        else:
            valid = not self.updated_steps and self.next_call is not None
        if not valid or (self.action != "finish" and (self.answer is not None or self.clarification is not None)):
            raise ValueError("Поля рішення суперечать обраній дії.")
        return self


class ClarificationReply(Input):
    reply: str = Field(min_length=1, max_length=3000, description="Відповідь водія на збережене запитання.")


class Approval(Input):
    decision: Literal["approve", "reject", "edit"]
    reason: str = Field(default="", max_length=300)
    args: BookingInput | None = None
    allow_duplicate: bool = Field(default=False, strict=True, description="Свідомо створити ще один ідентичний запис.")

    @model_validator(mode="after")
    def edit_arguments(self) -> Self:
        if (self.decision == "edit") != (self.args is not None):
            raise ValueError("Повні параметри бронювання потрібні лише для edit.")
        if self.decision == "reject" and self.allow_duplicate:
            raise ValueError("Відмова несумісна з дозволом на повторне бронювання.")
        return self
