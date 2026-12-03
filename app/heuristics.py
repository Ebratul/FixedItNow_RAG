"""Deterministic extraction used when the language model is unavailable.

Small on purpose: it recognises the eight divisions, the seeded service
categories (English, Bangla and common Banglish words), a budget and a minimum
experience. It never guesses beyond that, so a miss produces a clarification
question rather than a wrong search.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from app.schemas import DIVISIONS, MAX_BUDGET_BDT, MIN_BUDGET_BDT
from app.text import ascii_digits

# Division names, districts and well-known areas, each mapped to its division (the directory filters by division).
# Same lists as the web app's smart search (frontend/src/lib/smart-query.ts); keep them in step.
_DIVISION_WORDS: dict[str, tuple[str, ...]] = {
    "Dhaka": (
        "dhaka", "dacca", "ঢাকা", "gazipur", "narayanganj", "narsingdi", "manikganj", "munshiganj", "tangail",
        "kishoreganj", "faridpur", "gopalganj", "madaripur", "rajbari", "shariatpur", "savar", "keraniganj", "tongi",
        "mirpur", "uttara", "dhanmondi", "gulshan", "banani", "baridhara", "bashundhara", "mohammadpur", "motijheel",
        "badda", "rampura", "khilgaon", "malibagh", "mohakhali", "farmgate", "tejgaon", "shyamoli", "jatrabari", "wari",
        "lalbagh", "old dhaka", "puran dhaka", "banasree", "aftabnagar", "mugda", "basabo", "kafrul", "pallabi",
        "গাজীপুর", "নারায়ণগঞ্জ", "মিরপুর", "উত্তরা", "ধানমন্ডি", "গুলশান",
    ),
    "Chattogram": (
        "chattogram", "chittagong", "chottogram", "ctg", "চট্টগ্রাম", "চট্রগ্রাম", "cox's bazar", "coxs bazar",
        "cox bazar", "cumilla", "comilla", "feni", "noakhali", "lakshmipur", "laxmipur", "chandpur", "brahmanbaria",
        "rangamati", "khagrachari", "bandarban", "agrabad", "halishahar", "nasirabad", "panchlaish", "khulshi",
        "কুমিল্লা", "কক্সবাজার", "ফেনী", "নোয়াখালী",
    ),
    "Rajshahi": (
        "rajshahi", "রাজশাহী", "bogura", "bogra", "pabna", "sirajganj", "natore", "naogaon", "chapainawabganj",
        "chapai nawabganj", "joypurhat", "বগুড়া", "পাবনা",
    ),
    "Khulna": (
        "khulna", "খুলনা", "jashore", "jessore", "satkhira", "bagerhat", "kushtia", "jhenaidah", "magura", "narail",
        "chuadanga", "meherpur", "যশোর", "কুষ্টিয়া",
    ),
    "Barishal": ("barishal", "barisal", "বরিশাল", "bhola", "patuakhali", "pirojpur", "jhalokati", "jhalakathi", "barguna"),
    "Sylhet": ("sylhet", "sileti", "সিলেট", "moulvibazar", "maulvibazar", "habiganj", "sunamganj", "sreemangal", "srimangal"),
    "Rangpur": (
        "rangpur", "রংপুর", "dinajpur", "kurigram", "gaibandha", "nilphamari", "lalmonirhat", "thakurgaon", "panchagarh",
        "saidpur", "দিনাজপুর",
    ),
    "Mymensingh": ("mymensingh", "mymensing", "ময়মনসিংহ", "jamalpur", "sherpur", "netrokona", "netrakona"),
}

# Keyed by the seeded category slugs; a slug missing from the live catalogue is ignored. English, Banglish, Bangla.
_CATEGORY_WORDS: dict[str, tuple[str, ...]] = {
    "electrical": (
        "electrician", "electrical", "electric", "electricity", "wiring", "rewiring", "wire", "switchboard", "switch board",
        "socket", "fuse", "circuit breaker", "light fitting", "ceiling fan", "fan repair", "current mistri", "bijli",
        "electric mistri", "ইলেকট্রিশিয়ান", "ইলেকট্রিক", "বিদ্যুৎ", "ওয়ারিং", "বৈদ্যুতিক",
    ),
    "plumbing": (
        "plumber", "plumbing", "pipe", "pipeline", "leak", "leakage", "faucet", "tap", "basin", "commode", "toilet",
        "drain", "water tank", "water line", "pani pore", "pani porche", "pani lik", "kol mistri", "plumbing mistri",
        "প্লাম্বার", "পাইপ", "লিক", "ট্যাপ", "পানি পড়",
    ),
    "ac-repair": (
        "ac", "a/c", "air conditioner", "air conditioning", "aircon", "air con", "ac service", "ac servicing", "ac repair",
        "ac technician", "ac mistri", "এসি", "এয়ার কন্ডিশনার",
    ),
    "home-cleaning": (
        "cleaning", "cleaner", "clean", "deep clean", "deep cleaning", "house cleaning", "home cleaning", "sofa cleaning",
        "carpet cleaning", "kitchen cleaning", "bathroom cleaning", "porishkar", "পরিষ্কার", "ক্লিনিং",
    ),
    "appliance-repair": (
        "washing machine", "fridge", "refrigerator", "freezer", "oven", "microwave", "geyser", "water heater",
        "appliance", "ওয়াশিং মেশিন", "ফ্রিজ", "রেফ্রিজারেটর", "মাইক্রোওয়েভ",
    ),
    # Not "রং": it is also the start of "রংপুর" (Rangpur).
    "painting": ("painter", "painting", "paint", "wall paint", "rong", "rong mistri", "rong korte", "পেইন্ট", "রঙ"),
    "carpentry": (
        "carpenter", "carpentry", "furniture", "woodwork", "wood work", "door repair", "cabinet", "kath mistri",
        "kather kaj", "কাঠমিস্ত্রি", "ফার্নিচার", "কার্পেন্টার", "কাঠ",
    ),
    "moving-shifting": (
        "moving", "shifting", "house shifting", "home shifting", "office shifting", "relocation", "packers", "movers",
        "basa bodol", "basha bodol", "basa shift", "বাসা বদল", "শিফটিং",
    ),
    "pest-control": (
        "pest", "pest control", "cockroach", "termite", "rodent", "rat", "mosquito", "bed bug", "bedbug", "telapoka",
        "tela poka", "uipoka", "idur", "তেলাপোকা", "উইপোকা", "ইঁদুর", "পেস্ট",
    ),
    "computer-it": (
        "laptop", "computer", "desktop", "pc", "wifi", "wi-fi", "network", "networking", "router", "internet", "printer",
        "software install", "windows install", "ল্যাপটপ", "কম্পিউটার", "ইন্টারনেট",
    ),
}

_WORD = re.compile(r"[\w'-]+", re.UNICODE)
_BUDGET_MARKED = re.compile(
    r"(?:under|below|within|max(?:imum)?|upto|up to|budget(?: is| of)?|less than|er moddhe|এর মধ্যে|টাকার মধ্যে|বাজেট)"
    r"\D{0,12}(\d[\d,]*)\s*(?:k\b|হাজার|hajar|thousand)?",
    re.IGNORECASE,
)
# "2k er moddhe", "1500 takar moddhe", "৫০০০ টাকার মধ্যে": the marker comes after the number.
_BUDGET_TRAILING = re.compile(
    r"(\d[\d,]*)\s*(?:k\b|hajar|হাজার|thousand)?\s*(?:taka|tk|টাকা)?\s*(?:r |er |এর |ের )?(?:moddhe|modhye|মধ্যে|or less)",
    re.IGNORECASE,
)
_BUDGET_CURRENCY = re.compile(
    r"(?:৳|bdt|tk\.?|taka)\s*(\d[\d,]*)|(\d[\d,]*)\s*(?:৳|bdt|tk\b|taka|টাকা)", re.IGNORECASE
)
_EXPERIENCE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?|bochor|bosor|বছর)", re.IGNORECASE)
_TIME_HINT = re.compile(
    r"\b(today|tomorrow|tonight|this weekend|weekend|morning|afternoon|evening|night|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|asap|urgent)\b|আজ|কাল|আগামীকাল|সকাল|বিকাল|সন্ধ্যা|রাত|সপ্তাহ",
    re.IGNORECASE,
)


def _contains(text: str, word: str) -> bool:
    """Latin words match whole words only (a plural "s"/"es" is allowed), so "ac" never matches "back" and "rat"
    never matches "separate". Bangla words match as substrings (Bangla attaches case endings: ঢাকায়, মিরপুরে)."""
    if word.isascii():
        return re.search(rf"(?<![^\W_]){re.escape(word)}(?:e?s)?(?![^\W_])", text) is not None
    return word in text


@cache
def _place_divisions() -> dict[str, frozenset[str]]:
    """Every district, upazila and city thana name (English and Bangla) -> the division(s) it lies in.

    Data: app/data/bd_locations.json, the same Bangladesh area tree as the API and the web app (8 divisions,
    64 districts, upazilas and the Dhaka / Chattogram city thanas). The assistant filters by division, so a place
    only tells us its division; names found in two divisions ("Kotwali") tell us nothing.
    """
    data = json.loads((Path(__file__).parent / "data" / "bd_locations.json").read_text(encoding="utf-8"))
    places: dict[str, set[str]] = {}
    for division in data["divisions"]:
        for district in division["districts"]:
            for node in [district, *district["upazilas"]]:
                for name in {node["name"].lower(), node["name"].lower().replace("-", " "), node["bn"]}:
                    if len(name) >= 4 and name not in {"sadar", "kotwali", "bandar"}:
                        places.setdefault(name, set()).add(division["name"])
    return {name: frozenset(divs) for name, divs in places.items()}


def find_location(text: str) -> str | None:
    lowered = text.lower()
    hits: set[str] = set()
    explicit: set[str] = set()
    for name, words in _DIVISION_WORDS.items():
        found = [w for w in words if _contains(lowered, w)]
        if found:
            hits.add(name)
            explicit.update(found)
    # The hand-written words win over the full list: "Mirpur" is the Dhaka thana people mean, not the Kushtia upazila.
    for place, divisions in _place_divisions().items():
        if len(divisions) == 1 and place not in explicit and _contains(lowered, place):
            hits |= divisions
    return next(iter(hits)) if len(hits) == 1 else None  # two divisions: ambiguous, ask


def find_category(text: str, available_slugs: set[str]) -> str | None:
    lowered = text.lower()
    hits = [
        slug
        for slug, words in _CATEGORY_WORDS.items()
        if slug in available_slugs and any(_contains(lowered, w) for w in words)
    ]
    return hits[0] if len(hits) == 1 else None


def find_budget(text: str) -> int | None:
    digits = ascii_digits(text).replace("৳", "৳ ")
    for pattern in (_BUDGET_MARKED, _BUDGET_TRAILING, _BUDGET_CURRENCY):
        match = pattern.search(digits)
        if not match:
            continue
        number = next(g for g in match.groups() if g)
        value = int(number.replace(",", ""))
        tail = digits[match.end() - 12 : match.end()].lower()
        if re.search(r"\d\s*k\b|thousand|hajar|হাজার", tail):
            value *= 1000
        if MIN_BUDGET_BDT <= value <= MAX_BUDGET_BDT:
            return value
    return None


def find_experience(text: str) -> int | None:
    match = _EXPERIENCE.search(ascii_digits(text))
    if not match:
        return None
    value = int(match.group(1))
    return value if 0 <= value <= 60 else None


def find_time_hint(text: str) -> str | None:
    match = _TIME_HINT.search(text)
    return match.group(0) if match else None


def extract(text: str, available_slugs: set[str]) -> dict[str, object]:
    found: dict[str, object] = {
        "category": find_category(text, available_slugs),
        "location": find_location(text),
        "max_budget_bdt": find_budget(text),
        "min_experience_years": find_experience(text),
        "preferred_time": find_time_hint(text),
    }
    return {k: v for k, v in found.items() if v is not None}


assert set(_DIVISION_WORDS) == set(DIVISIONS)
