import csv
import json

import pytest

from src import personalize_advice_rows as personalize


def profile(**overrides):
    values = {
        "client_id": 1,
        "name": "A Client",
        "age": 45,
        "job": "Analyst",
        "salary": 90000,
        "emergency_fund": 18000,
        "retirement_401k": 120000,
        "investment": 24000,
        "total_debt": 22000,
        "years_until_retirement": 20,
    }
    return values | overrides


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('["a", "b"]', ["a", "b"]),
        ("['a', 'b']", ["a", "b"]),
        ('"one context"', ["one context"]),
        ('[{"client_id": 3}]', ['{"client_id": 3}']),
    ],
)
def test_parse_contexts_supports_json_python_literals_and_scalars(raw, expected):
    assert personalize._parse_contexts(raw) == expected


def test_profile_extraction_and_formatting_helpers():
    encoded = json.dumps(profile())
    assert personalize._profile_from_context(encoded)["client_id"] == 1
    assert personalize._profile_from_context("not json") is None
    assert personalize._profile_from_context('["not a profile"]') is None
    assert personalize._money(1234.5) == "$1,234"
    assert [personalize._ratio_status(v, 10) for v in (11, 9, 10)] == [
        "above",
        "below",
        "at",
    ]


@pytest.mark.parametrize(
    "topic, profile_values, expected",
    [
        ("budgeting", {}, "take-home pay"),
        ("debt", {}, "one-third guideline"),
        ("debt", {"salary": 0}, "can't compare"),
        ("emergency", {}, "six months"),
        ("housing", {}, "one-fourth screen"),
        ("housing", {"salary": 0}, "salary of $0"),
        ("investment", {}, "intermediate time-horizon"),
        ("investment", {"years_until_retirement": 27}, "aggressive time-horizon"),
        ("investment", {"years_until_retirement": 5}, "conservative time-horizon"),
        ("investment", {"job": "Retired", "years_until_retirement": 0}, "retired"),
        ("retirement", {}, "employer offer"),
        ("retirement", {"years_until_retirement": 0}, "sustainable withdrawal"),
    ],
)
def test_personalization_topic_branches(topic, profile_values, expected):
    answer = personalize._personalization(topic, profile(**profile_values))
    assert expected.lower() in answer.lower()


def test_unknown_personalization_topic_raises():
    with pytest.raises(ValueError, match="Unsupported advice topic"):
        personalize._personalization("unknown", profile())


def test_personalize_dataset_updates_advice_and_preserves_no_record(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    output = tmp_path / "personalized.csv"
    with source.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["user_input", "reference_contexts", "reference"])
        writer.writeheader()
        writer.writerows(
            [
                {
                    "user_input": "budget question",
                    "reference_contexts": json.dumps(["# Budgeting and Cash Flow Advice\nAdvice text"]),
                    "reference": "Original answer",
                },
                {
                    "user_input": "missing question",
                    "reference_contexts": json.dumps(["No Records Found"]),
                    "reference": "No match answer",
                },
                {
                    "user_input": "profile source",
                    "reference_contexts": json.dumps([json.dumps(profile())]),
                    "reference": "Profile answer",
                },
            ]
        )
    monkeypatch.setattr(personalize, "PROJECT_ROOT", tmp_path)

    changed, skipped = personalize.personalize_dataset(
        "source.csv", "personalized.csv", test_set=False
    )

    with output.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert (changed, skipped) == (1, 1)
    assert rows[0]["reference"].startswith("Original answer\n\n")
    assert "take-home pay" in rows[0]["reference"]
    contexts = json.loads(rows[0]["reference_contexts"])
    assert json.loads(contexts[0])["name"] == "A Client"
    assert rows[1]["reference"] == "No match answer"
    assert rows[1]["reference_contexts"] == json.dumps(["No Records Found"])
    assert '"Original answer' in output.read_text(encoding="utf-8")


def test_personalize_requires_eligible_profile(tmp_path, monkeypatch):
    source = tmp_path / "empty.csv"
    source.write_text("user_input,reference_contexts,reference\n", encoding="utf-8")
    monkeypatch.setattr(personalize, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="No eligible client profiles"):
        personalize.personalize_dataset("empty.csv", "out.csv", test_set=True)
