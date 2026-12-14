"""Create personalized copies of advice-only rows in the synthetic datasets.

The original CSVs remain unchanged. Advice document contexts are replaced in
the copies with client profile JSON, and the existing answer is retained with
a profile-specific application grounded in fields present in that record.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_contexts(raw: str) -> list[str]:
    # Ragas CSVs may serialize lists as either JSON or Python-style literals.
    try:
        contexts = json.loads(raw)
    except json.JSONDecodeError:
        contexts = ast.literal_eval(raw)
    if isinstance(contexts, str):
        contexts = [contexts]
    return [value if isinstance(value, str) else json.dumps(value) for value in contexts]


def _profile_from_context(context: str) -> dict | None:
    try:
        profile = json.loads(context)
    except json.JSONDecodeError:
        return None
    return profile if isinstance(profile, dict) and "client_id" in profile else None


def _money(value: int | float) -> str:
    return f"${value:,.0f}"


def _ratio_status(value: float, threshold: float) -> str:
    if value > threshold:
        return "above"
    if value < threshold:
        return "below"
    return "at"


def _personalization(topic: str, profile: dict) -> str:
    # Keep each topic's follow-up grounded in fields present in the profile;
    # ask for missing inputs instead of filling them with invented values.
    salary = profile["salary"]
    debt = profile["total_debt"]
    emergency_fund = profile["emergency_fund"]
    investments = profile["investment"]
    retirement_401k = profile["retirement_401k"]
    years = profile["years_until_retirement"]
    retired = profile["job"].strip().lower() == "retired" or years == 0

    if topic == "budgeting":
        income_line = (
            f"annual salary of {_money(salary)}"
            if salary > 0
            else "salary of $0"
        )
        return (
            f"Your profile shows an {income_line}, an emergency fund of "
            f"{_money(emergency_fund)}, and total debt of {_money(debt)}. To build "
            "a realistic monthly budget, what is your take-home pay, what are your "
            "monthly expenses, and do you have other income sources? Which goal "
            "would you like to prioritize: paying down debt, building savings, or "
            "contributing to retirement?"
        )

    if topic == "debt":
        if salary <= 0:
            return (
                f"Your profile shows total debt of {_money(debt)} and salary of "
                "$0. I can't compare the debt with annual income using this record "
                "alone. What income do you receive from sources such as a pension "
                "or Social Security? What are the interest rates and minimum "
                "payments for your debts?"
            )
        threshold = salary / 3
        percentage = debt / salary * 100
        status = _ratio_status(debt, threshold)
        comparison = (
            f"Your profile shows annual salary of {_money(salary)} and total debt "
            f"of {_money(debt)} ({percentage:.1f}% of salary), {status} the "
            f"one-third guideline of about {_money(threshold)}."
        )
        followup = (
            " To decide which balances to prioritize, what are the interest rates "
            "and minimum payments for each debt?"
        )
        return comparison + followup

    if topic == "emergency":
        monthly_limit = emergency_fund / 6
        return (
            f"Your profile shows an emergency fund of {_money(emergency_fund)}. "
            "What are your monthly expenses? At that balance, the fund would cover "
            f"six months if your expenses are at most about {_money(monthly_limit)} "
            "per month. Once I know your expenses, I can assess whether it meets "
            "the six-month goal."
        )

    if topic == "housing":
        if salary <= 0:
            debt_note = (
                f"Your profile shows total debt of {_money(debt)} and salary of $0, "
                "so I can't evaluate the one-fourth-of-annual-income screen from "
                "salary alone. What annual income do you receive from retirement "
                "or other sources?"
            )
        else:
            threshold = salary / 4
            status = _ratio_status(debt, threshold)
            debt_note = (
                f"Your profile shows annual salary of {_money(salary)} and total "
                f"debt of {_money(debt)}, {status} the one-fourth screen of about "
                f"{_money(threshold)}."
            )
        return (
            f"{debt_note} You also have an emergency fund of "
            f"{_money(emergency_fund)} and investments of {_money(investments)}, "
            "but I need a few more details to assess your emergency reserve and home "
            "affordability. What are your monthly expenses and debt payments? What "
            "home price are you considering, and how much would you be comfortable "
            "using for a down payment? Meeting the debt screen alone isn't enough "
            "to conclude that a home is affordable."
        )

    if topic == "investment":
        if retired:
            return (
                f"Your profile indicates you are retired and lists a 401(k) "
                f"balance of {_money(retirement_401k)} and other investments of "
                f"{_money(investments)}. The pre-retirement timeline categories "
                "do not determine an appropriate allocation on their own. What are "
                "your annual income sources, monthly expenses, planned withdrawals, "
                "and comfort with investment risk?"
            )
        if years > 25:
            allocation = "aggressive"
        elif years >= 10:
            allocation = "intermediate"
        else:
            allocation = "conservative"
        return (
            f"Your profile shows {years} years until retirement, which falls in the "
            f"{allocation} time-horizon category described above. It also lists a "
            f"401(k) balance of {_money(retirement_401k)} and other investments "
            f"of {_money(investments)}. To tailor the allocation, what is your "
            "comfort with investment risk, and will you need to use any of these "
            "funds before retirement?"
        )

    if topic == "retirement":
        balances = (
            f"a 401(k) balance of {_money(retirement_401k)}, other investments of "
            f"{_money(investments)}, and total debt of {_money(debt)}"
        )
        if retired:
            return (
                f"Your profile indicates you are retired and lists {balances}. "
                "To assess a sustainable withdrawal plan, what income do you receive "
                "from pensions, Social Security, or other sources? What are your "
                "monthly expenses and healthcare costs, and how much are you "
                "withdrawing now?"
            )
        return (
            f"Your profile shows annual salary of {_money(salary)}, {years} years "
            f"until retirement, {balances}. It does not include expected retirement "
            "expenses, pension or Social Security income, healthcare costs, or an "
            "employer match. What monthly expenses do you expect in retirement? "
            "Do you expect pension or Social Security income, what healthcare costs "
            "should we plan for, and does your employer offer a retirement match?"
        )

    raise ValueError(f"Unsupported advice topic: {topic}")


TOPICS = {
    "# Budgeting and Cash Flow Advice": "budgeting",
    "# Debt to Income Advice": "debt",
    "# Emergency Fund Advice": "emergency",
    "# Housing Advice": "housing",
    "# Investment Strategies": "investment",
    "# Retirement Readiness Advice": "retirement",
}


def personalize_dataset(source_name: str, output_name: str, *, test_set: bool) -> tuple[int, int]:
    # Load the whole CSV so rows can be updated while preserving its columns
    # and leaving the original source file untouched.
    source_path = PROJECT_ROOT / source_name
    output_path = PROJECT_ROOT / output_name
    with source_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = reader.fieldnames
        rows = list(reader)

    # Gather profiles already present in contexts, then select only the split
    # appropriate for this output (training IDs or held-out test IDs).
    profiles: dict[int, dict] = {}
    for row in rows:
        for context in _parse_contexts(row["reference_contexts"]):
            profile = _profile_from_context(context)
            if profile is not None:
                profiles[profile["client_id"]] = profile

    eligible_profiles = sorted(
        (
            profile
            for profile in profiles.values()
            if (profile["client_id"] >= 21 if test_set else profile["client_id"] < 21)
        ),
        key=lambda profile: profile["client_id"],
    )
    if not eligible_profiles:
        raise ValueError(f"No eligible client profiles found in {source_name}")

    personalized = 0
    skipped_no_record = 0
    profile_index = 0
    # Advice-only rows get a rotating eligible profile; missing-record rows
    # deliberately remain unchanged because they have no client to personalize.
    for row in rows:
        contexts = _parse_contexts(row["reference_contexts"])
        if any(context.strip() == "No Records Found" for context in contexts):
            skipped_no_record += 1
            continue

        topic = None
        for context in contexts:
            first_line = context.lstrip().splitlines()[0] if context.strip() else ""
            if first_line in TOPICS:
                topic = TOPICS[first_line]
                break
        if topic is None:
            continue

        profile = eligible_profiles[profile_index % len(eligible_profiles)]
        profile_index += 1
        row["reference_contexts"] = json.dumps(
            [json.dumps(profile, ensure_ascii=False, indent=2)], ensure_ascii=False
        )
        existing_answer = row["reference"].rstrip()
        row["reference"] = (
            existing_answer
            + "\n\n"
            + _personalization(topic, profile)
        )
        personalized += 1

    # Quote every field so embedded JSON/newlines stay valid CSV content.
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=fieldnames, quoting=csv.QUOTE_ALL
        )
        writer.writeheader()
        writer.writerows(rows)
    return personalized, skipped_no_record


def main() -> None:
    # Create parallel personalized copies for training and test data.
    for source, output, is_test in (
        ("synthetic_dataset.csv", "synthetic_dataset_personalized.csv", False),
        ("synthetic_test_data.csv", "synthetic_test_data_personalized.csv", True),
    ):
        personalized, no_record = personalize_dataset(source, output, test_set=is_test)
        print(
            f"{output}: personalized {personalized} advice rows; "
            f"left {no_record} No Records Found rows unchanged."
        )


if __name__ == "__main__":
    main()
