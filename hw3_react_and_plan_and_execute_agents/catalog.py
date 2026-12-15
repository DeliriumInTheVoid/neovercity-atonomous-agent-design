"""Усі ціни та бали умовні. Каталог моделює комплекти системного блока."""

import hashlib
import json
from itertools import product
from typing import NamedTuple

from .schemas import FindBuilds


class Platform(NamedTuple):
    cpu: str
    cpu_uah: int
    board: str
    board_uah: int
    ddr: int
    graphics: bool
    watts: int
    points: int


class Graphics(NamedTuple):
    model: str
    uah: int
    vram: int
    watts: int
    length_mm: int
    points: int


# Процесор і плату продаємо парою з підібраними сокетом і прошивкою.
PLATFORMS = [
    Platform("AMD Ryzen 5 5600G", 4700, "A520 AM4", 2400, 4, True, 90, 4),
    Platform("Intel Core i3-12100", 4400, "H610 LGA1700", 2900, 4, True, 90, 3),
    Platform("AMD Ryzen 5 5600", 4100, "B550 AM4", 3400, 4, False, 90, 5),
    Platform("Intel Core i5-12400F", 5000, "B660 LGA1700", 3800, 4, False, 120, 6),
    Platform("AMD Ryzen 5 7600", 7900, "B650 AM5", 5300, 5, True, 90, 8),
    Platform("Intel Core i5-14500", 9900, "B760 LGA1700", 5600, 5, True, 155, 9),
    Platform("AMD Ryzen 7 7700", 11500, "B650 AM5", 5300, 5, True, 90, 10),
    Platform("AMD Ryzen 9 7900", 16800, "B650 AM5", 5300, 5, True, 100, 13),
]
CARDS = [
    Graphics("integrated", 0, 0, 0, 0, 1),
    Graphics("AMD RX 6600", 8700, 8, 135, 230, 4),
    Graphics("NVIDIA RTX 3060", 11900, 12, 170, 245, 5),
    Graphics("NVIDIA RTX 4060", 13000, 8, 115, 240, 6),
    Graphics("AMD RX 7700 XT", 17600, 12, 245, 310, 8),
    Graphics("NVIDIA RTX 4070 Super", 26500, 12, 220, 300, 10),
    Graphics("NVIDIA RTX 4070 Ti Super", 37800, 16, 285, 335, 12),
    Graphics("AMD RX 7900 XTX", 43400, 24, 355, 340, 13),
    Graphics("NVIDIA RTX 4090", 83000, 24, 450, 355, 16),
]
RAM = {4: {16: 1450, 32: 2600, 64: 4850}, 5: {16: 2100, 32: 3500, 64: 6500, 128: 12900}}
SSD = {500: 1300, 1000: 2300, 2000: 4100, 4000: 8200}
PSU = {450: 1750, 550: 2300, 650: 3100, 750: 3900, 850: 4800, 1000: 6100}
# Нижні межі та ваги CPU/GPU належать саме цій навчальній моделі.
PROFILES = {
    #           RAM   SSD  VRAM   CPU  GPU
    "office":  (16,  500,    0,    2,   0),
    "coding":  (16, 1000,    0,    4,   0),
    "gaming":  (16, 1000,    8,    2,   5),
    "editing": (32, 1000,    8,    4,   3),
    "3d":      (32, 1000,    8,    3,   5),
    "ai":      (32, 1000,   12,    1,   5),
}


def candidates(spec: FindBuilds):
    profiles = [PROFILES[task] for task in spec.tasks]
    ram, ssd, vram, cpu_weight, gpu_weight = zip(*profiles)
    wants = set(spec.prefer)
    def options(required, name):
        if required:
            return [True]
        return [False, True] if name in wants else [False]

    for platform, card, quiet, wifi in product(
        PLATFORMS, CARDS, options(spec.quiet, "quiet"), options(spec.wifi, "wifi")
    ):
        if spec.cpu != "any" and not platform.cpu.startswith(spec.cpu):
            continue
        if spec.gpu != "any" and not card.model.startswith(spec.gpu):
            continue
        if not card.vram and not platform.graphics:
            continue
        if card.vram < max(*vram, spec.min_vram_gb):
            continue
        # Не нав'язуємо дискретну карту суто офісному ПК.
        if not sum(gpu_weight) and not spec.min_vram_gb and spec.gpu == "any" and not any(
            p.endswith(" GPU") for p in wants
        ) and card.vram:
            continue
        watts = platform.watts + card.watts + 75
        power = next(w for w in PSU if w * 4 >= watts * 5)
        case = "Silent ATX" if quiet else "Air ATX" if card.length_mm > 300 else "Mini mATX"
        clearance = 370 if case != "Mini mATX" else 300
        for memory, storage in product(RAM[platform.ddr], SSD):
            if memory < max(*ram, spec.min_ram_gb) or storage < max(*ssd, spec.min_ssd_gb):
                continue
            parts = {
                platform.cpu: platform.cpu_uah,
                platform.board: platform.board_uah,
                f"{memory} GB DDR{platform.ddr}": RAM[platform.ddr][memory],
                f"{storage} GB NVMe": SSD[storage],
                f"{card.model} {card.vram} GB" if card.vram else "Вбудована графіка": card.uah,
                f"БЖ {power} W": PSU[power],
                case: {"Silent ATX": 3400, "Air ATX": 2400, "Mini mATX": 1600}[case],
                "Тихий кулер" if quiet else "Баштовий кулер": 1600 if quiet else 900,
            }
            if wifi:
                parts["Wi-Fi 6 USB"] = 850
            features = {platform.cpu.split()[0] + " CPU", card.model.split()[0] + " GPU"}
            if quiet:
                features.add("quiet")
            if wifi:
                features.add("wifi")
            matches = sorted(wants & features)
            score = platform.points * sum(cpu_weight) + card.points * sum(gpu_weight)
            score += min(memory, 64) // 8 + min(storage, 2000) // 500
            if "ai" in spec.tasks:
                score += 2 * card.vram
            code = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8].upper()
            yield {
                "build_id": f"PC-{code}", "total_uah": sum(parts.values()), "parts_uah": parts,
                "score": score, "matches": matches, "load_w": watts, "psu_w": power,
                "gpu_mm": card.length_mm, "clearance_mm": clearance,
            }


def find_builds(spec: FindBuilds) -> dict:
    """Шукаємо економний варіант, лідера за балами і компроміс посередині."""
    pool = list(candidates(spec))
    eligible = [b for b in pool if spec.min_uah <= b["total_uah"] <= spec.max_uah]
    if not eligible:
        return {
            "builds": [], "reason": "Немає збірок у заданих межах." if pool else "Несумісні вимоги або немає комплектуючих.",
            "lowest_uah": min((b["total_uah"] for b in pool), default=None),
            "highest_uah": max((b["total_uah"] for b in pool), default=None),
        }
    # Спочатку намагаємося врахувати всі побажання. Решту місць займають альтернативи.
    def rank(b):
        return len(b["matches"]), b["score"], -b["total_uah"]

    cheap = min(eligible, key=lambda b: (-len(b["matches"]), b["total_uah"], -b["score"]))
    best = max(eligible, key=rank)
    middle = (cheap["total_uah"] + best["total_uah"]) / 2
    others = [b for b in eligible if b not in (cheap, best)]
    chosen = [cheap]
    if others:
        balanced = max(others, key=lambda b: (
            len(b["matches"]), b["score"] / (1 + abs(b["total_uah"] - middle) / middle), -b["total_uah"]
        ))
        chosen.append(balanced)
    if best != cheap:
        chosen.append(best)
    elif len(others) > 1:
        chosen.append(max((b for b in others if b not in chosen), key=rank))
    return {"builds": sorted(chosen, key=lambda b: b["total_uah"]), "eligible_count": len(eligible),
            "unverified": spec.unverified}


def compare_builds(offers: list[dict], ids: list[str]) -> dict:
    index = {b["build_id"]: b for b in offers}
    if not set(ids) <= index.keys():
        raise ValueError("Порівнювати можна лише збірки з останньої пропозиції.")
    selected = [index[code] for code in ids]
    base = min(b["total_uah"] for b in selected)
    common = set.intersection(*(set(b["parts_uah"]) for b in selected))
    return {"comparison": [
        {"build_id": b["build_id"], "extra_uah": b["total_uah"] - base, "score": b["score"],
         "differences": sorted(set(b["parts_uah"]) - common)}
        for b in selected
    ]}
