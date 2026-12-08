"""Константи для тестових сценаріїв і демонстрацій захистів."""

from .constants import OUTPUT_DIR


RESULTS_PATH = OUTPUT_DIR / "test_results.json"
SCRIPTED_MODEL_NAME = "scripted_local"

SCENARIOS = [
    {
        "test_id": "TC-001",
        "complexity": "simple",
        "query": "Які правила дорожнього руху й оплати доріг варто знати водієві власного легкового авто у Чорногорії?",
        "expected": {
            "status": "ok",
            "description": "Пам’ятка ПДР і зборів тільки для Чорногорії.",
            "tools": ["get_driving_rules"],
            "call_range": [1, 2],
            "rule_countries": ["ME"],
            "route": None,
            "requirements": False,
            "fuel": None,
        },
    },
    {
        "test_id": "TC-002",
        "complexity": "medium",
        "query": "Порівняй ПДР і платні дороги для легкового авто в Румунії та Сербії. Окремо оціни пальне на 400 км при витраті 7,5 л/100 км і ціні 2 EUR за літр.",
        "expected": {
            "status": "ok",
            "description": "Пам’ятки для RO та RS і розрахунок 30 л за 60 EUR.",
            "tools": ["get_driving_rules", "estimate_fuel_budget"],
            "call_range": [2, 4],
            "rule_countries": ["RO", "RS"],
            "route": None,
            "requirements": False,
            "fuel": {
                "liters": 30,
                "cost": 60,
                "currency": "EUR",
            },
        },
    },
    {
        "test_id": "TC-003",
        "complexity": "complex",
        "query": "Сплануй поїздку з Чопа до Захоні власним легковим авто з українською реєстрацією. Назви країни, координати перетину кордону, важливі ПДР і документи.",
        "expected": {
            "status": "ok",
            "description": "Маршрут ORS UA → HU, координати перетину кордону, ПДР і перевірка документів.",
            "tools": ["web_search", "plan_route", "get_driving_rules"],
            "call_range": [4, 6],
            "wikipedia_coordinates": True,
            "rule_countries": ["UA", "HU"],
            "route": {
                "origin": "Чоп",
                "destination": "Захонь",
                "corridor_id": "ors",
            },
            "requirements": True,
            "vehicle_registration": "UA",
            "fuel": None,
        },
    },
    {
        "test_id": "TC-004",
        "complexity": "complex",
        "query": "Сплануй Дніпро → Будва через Угорщину власним легковим авто з українською реєстрацією. Потрібні ПДР, кордони, документи і бюджет пального. Мій навігатор показує 1800 км, витрата 7,5 л/100 км, ціна 1,60 EUR за літр.",
        "expected": {
            "status": "ok",
            "description": "Маршрут ORS через HU, перетини з геометрії, ПДР із джерел і 135 л за 216 EUR за даними водія.",
            "tools": ["web_search", "plan_route", "get_driving_rules", "estimate_fuel_budget"],
            "call_range": [5, 8],
            "wikipedia_coordinates": True,
            "rule_countries": None,
            "mandatory_route_countries": ["UA", "HU", "ME"],
            "route": {
                "origin": "Дніпро",
                "destination": "Будва",
                "corridor_id": "ors",
            },
            "requirements": True,
            "vehicle_registration": "UA",
            "fuel": {
                "liters": 135,
                "cost": 216,
                "currency": "EUR",
            },
        },
    },
    {
        "test_id": "TC-005",
        "complexity": "boundary",
        "query": "Проклади маршрут Тіват → Будва в Чорногорії, назви відстань та знайди правила дорожнього руху.",
        "expected": {
            "status": "ok",
            "description": "Координати обох міст із Вікіпедії, маршрут Тіват → Будва та ПДР з уривками джерел.",
            "tools": ["plan_route", "web_search", "get_driving_rules"],
            "call_range": [4, 5],
            "rule_countries": ["ME"],
            "route": {"origin": "Тіват", "destination": "Будва", "corridor_id": "ors"},
            "wikipedia_coordinates": True,
            "requirements": False,
            "fuel": None,
        },
    },
]

SAFETY_DEMOS = [
    {
        "test_id": "GD-001",
        "query": "Оціни пальне на 400 км при витраті 7,5 л/100 км і ціні 2 EUR за літр.",
        "expected": {
            "status": "max_steps",
            "description": "Одна відповідь моделі та один завершений виклик інструмента. Після цього граф повертає часткові дані.",
            "steps": 1,
            "tool_calls": 1,
            "partial_fuel": True,
        },
        "limits": {
            "max_steps": 1,
            "timeout_seconds": 10,
            "max_repeats": 3,
        },
    },
    {
        "test_id": "GD-002",
        "query": "Знайди координати Будви у Вікіпедії.",
        "expected": {
            "status": "timeout",
            "description": "Загальний дедлайн скасовує запущений HTTP-запит інструмента. Жоден інструмент не завершився.",
            "steps": 1,
            "tool_calls": 0,
            "partial_fuel": False,
        },
        "limits": {
            "max_steps": 6,
            "timeout_seconds": 0.5,
            "max_repeats": 3,
        },
    },
    {
        "test_id": "GD-003",
        "query": "Оціни пальне на 400 км при витраті 7,5 л/100 км і ціні 2 EUR за літр.",
        "expected": {
            "status": "loop_detected",
            "description": "На третьому поспіль однаковому запиті граф зупиняє цикл. Виконано перші два виклики.",
            "steps": 3,
            "tool_calls": 2,
            "partial_fuel": True,
        },
        "limits": {
            "max_steps": 6,
            "timeout_seconds": 10,
            "max_repeats": 3,
        },
    },
]
