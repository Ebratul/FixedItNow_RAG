"""Rule-based extraction (simple mode): English, Banglish and Bangla requests."""

import pytest

from app.heuristics import extract

SLUGS = {
    "electrical", "plumbing", "ac-repair", "home-cleaning", "appliance-repair", "painting", "carpentry",
    "moving-shifting", "pest-control", "computer-it",
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I need an electrician in Dhaka under 1500 taka", {"category": "electrical", "location": "Dhaka", "max_budget_bdt": 1500}),
        ("plumbers in Sylhet", {"category": "plumbing", "location": "Sylhet"}),
        # Banglish, areas and districts map to their division
        ("mirpur e ac thik korar lok lagbe 2000 takar moddhe", {"category": "ac-repair", "location": "Dhaka", "max_budget_bdt": 2000}),
        ("cumilla te basa bodol korte chai", {"category": "moving-shifting", "location": "Chattogram"}),
        ("telapoka marar lok dorkar bogura", {"category": "pest-control", "location": "Rajshahi"}),
        ("rong mistri lagbe 2k er moddhe", {"category": "painting", "max_budget_bdt": 2000}),
        ("kath mistri 3 bochor experience", {"category": "carpentry", "min_experience_years": 3}),
        # Bangla script and Bangla digits
        ("ঢাকায় এসি ঠিক করার জন্য একজন দরকার ১৫০০ টাকার মধ্যে", {"category": "ac-repair", "location": "Dhaka", "max_budget_bdt": 1500}),
        ("রংপুরে ইলেকট্রিশিয়ান চাই", {"category": "electrical", "location": "Rangpur"}),
    ],
)
def test_extracts_service_place_budget_and_experience(text: str, expected: dict[str, object]) -> None:
    assert extract(text, SLUGS) == expected


def test_short_words_match_whole_words_only() -> None:
    assert "category" not in extract("my back hurts", SLUGS)  # "ac" inside "back"
    assert "category" not in extract("a separate issue", SLUGS)  # "rat" inside "separate"
    assert extract("ac", SLUGS) == {"category": "ac-repair"}


def test_ambiguity_and_unknown_categories_are_not_guessed() -> None:
    assert "category" not in extract("plumber and electrician", SLUGS)
    assert "location" not in extract("dhaka or sylhet", SLUGS)
    assert "category" not in extract("electrician", {"plumbing"})
