
from datetime import date, timedelta

import pytest

from reviews import (
    classify,
    explore_complaint_patterns,
    top_complaint_priorities,
    weekly_report,
)
from reviews import classifier as classifier_module


def test_empty_input():
    assert classify([]) == []


def test_obvious_complaints():
    results = classify([
        "My food arrived very late",
        "The food was cold",
        "I received the wrong item",
        "The delivery person was rude",
        "The app crashed during payment",
    ])

    expected = [
        "late_delivery",
        "cold_food",
        "wrong_item",
        "rude_staff",
        "app_issue",
    ]

    assert [r["theme"] for r in results] == expected
    assert all(r["sentiment"] == "negative" for r in results)


def test_weekly_report_empty():
    assert weekly_report([], "2026-10-05") == []


def test_weekly_report_ignores_other():
    reviews = [
        {
            "date": "2026-10-05",
            "text": "Bad taste",
            "theme": "other",
            "sentiment": "negative",
        }
    ]
    assert weekly_report(reviews, "2026-10-05") == []


def test_single_item_input_returns_one_valid_prediction():
    result = classify(["The app crashed during payment"])
    assert len(result) == 1
    assert result[0]["theme"] == "app_issue"
    assert result[0]["sentiment"] == "negative"


def test_typos_and_hinglish_are_classified():
    results = classify([
        "khana bilkul thanda tha",
        "delivry was soo late yaar",
    ])
    assert [result["theme"] for result in results] == [
        "cold_food",
        "late_delivery",
    ]
    assert all(result["sentiment"] == "negative" for result in results)


def test_positive_negative_and_neutral_sentiments():
    results = classify([
        "Loved the biryani, fresh and tasty",
        "The app crashed and payment failed",
        "No issues, it was fine",
    ])
    assert [result["sentiment"] for result in results] == [
        "positive",
        "negative",
        "neutral",
    ]


def test_sarcastic_complaint_is_negative():
    result = classify(["Great, only 90 minutes late"])[0]
    assert result == {"theme": "late_delivery", "sentiment": "negative"}


def test_first_supported_complaint_takes_priority():
    result = classify(["Price is too high, and my food arrived cold"])[0]
    assert result["theme"] == "price"


def test_unsupported_complaint_uses_other_theme():
    result = classify(["The packaging had a small tear"])[0]
    assert result["theme"] == "other"


def test_weekly_report_includes_week_boundaries_only():
    reviews = [
        {"date": "2026-10-04", "text": "before", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "Monday", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-11", "text": "Sunday", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-12", "text": "after", "theme": "price", "sentiment": "negative"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "price", "count": 2, "example": "Monday"},
    ]


def test_weekly_report_excludes_positive_and_other_reviews():
    reviews = [
        {"date": "2026-10-05", "text": "positive complaint", "theme": "price", "sentiment": "positive"},
        {"date": "2026-10-05", "text": "unlisted complaint", "theme": "other", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "included complaint", "theme": "cold_food", "sentiment": "negative"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 1, "example": "included complaint"},
    ]


def test_weekly_report_breaks_count_ties_alphabetically():
    reviews = [
        {"date": "2026-10-05", "text": theme, "theme": theme, "sentiment": "negative"}
        for theme in ("price", "late_delivery", "cold_food", "app_issue")
    ]
    assert [item["theme"] for item in weekly_report(reviews, "2026-10-05")] == [
        "app_issue",
        "cold_food",
        "late_delivery",
    ]


def test_weekly_report_uses_first_example_for_equal_dates():
    reviews = [
        {"date": "2026-10-06", "text": "first in input", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "second in input", "theme": "price", "sentiment": "negative"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "price", "count": 2, "example": "first in input"},
    ]


def test_weekly_report_uses_existing_labels_and_classifies_missing_ones(monkeypatch):
    calls = []

    def fake_classify(texts):
        calls.append(texts)
        return [{"theme": "cold_food", "sentiment": "negative"}]

    monkeypatch.setattr(classifier_module, "classify", fake_classify)
    reviews = [
        {"date": "2026-10-05", "text": "wrong item", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "unlabelled complaint", "theme": "", "sentiment": ""},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 1, "example": "unlabelled complaint"},
        {"theme": "price", "count": 1, "example": "wrong item"},
    ]
    assert calls == [["unlabelled complaint"]]


def priority_review(theme, sentiment="negative", text=None, day=None):
    review = {
        "theme": theme,
        "sentiment": sentiment,
        "text": text or theme,
    }
    if day is not None:
        review["date"] = day
    return review


def test_priorities_rank_counts_calculate_shares_and_include_actions():
    reviews = [
        priority_review("late_delivery", text="late one"),
        priority_review("late_delivery", text="late two"),
        priority_review("late_delivery", text="late three"),
        priority_review("cold_food", text="cold one"),
        priority_review("cold_food", text="cold two"),
        priority_review("price", text="price issue"),
        priority_review("other", text="other negative"),
        priority_review("app_issue", sentiment="positive"),
    ]

    got = top_complaint_priorities(reviews)

    assert [item["theme"] for item in got] == [
        "late_delivery",
        "cold_food",
        "price",
    ]
    assert [item["count"] for item in got] == [3, 2, 1]
    assert [item["percentage"] for item in got] == [42.9, 28.6, 14.3]
    assert [item["example"] for item in got] == [
        "late one",
        "cold one",
        "price issue",
    ]
    assert all(item["action"] for item in got)
    assert all(item["trend"] is None for item in got)


def test_priorities_break_count_ties_alphabetically():
    reviews = [
        priority_review(theme)
        for theme in ("price", "late_delivery", "cold_food", "app_issue")
    ]
    assert [item["theme"] for item in top_complaint_priorities(reviews)] == [
        "app_issue",
        "cold_food",
        "late_delivery",
    ]


def test_priorities_return_fewer_than_three_available_themes():
    reviews = [
        priority_review("price"),
        priority_review("price"),
        priority_review("cold_food"),
    ]
    assert [item["theme"] for item in top_complaint_priorities(reviews)] == [
        "price",
        "cold_food",
    ]


def test_priorities_handle_empty_reviews():
    assert top_complaint_priorities([]) == []


def test_priorities_classify_missing_labels_and_keep_existing_valid_label(monkeypatch):
    calls = []

    def fake_classify(texts):
        calls.append(texts)
        return [{"theme": "cold_food", "sentiment": "negative"}]

    monkeypatch.setattr(classifier_module, "classify", fake_classify)
    reviews = [
        priority_review("price", sentiment="", text="missing sentiment"),
        priority_review("", sentiment="negative", text="missing theme"),
    ]

    got = top_complaint_priorities(reviews)

    assert [(item["theme"], item["count"]) for item in got] == [
        ("cold_food", 1),
        ("price", 1),
    ]
    assert calls == [["missing sentiment"], ["missing theme"]]


def test_priorities_filter_reporting_week_boundaries():
    reviews = [
        priority_review("price", text="previous week", day="2026-10-04"),
        priority_review("price", text="week starts", day="2026-10-05"),
        priority_review("price", text="week ends", day="2026-10-11"),
        priority_review("price", text="next week", day="2026-10-12"),
        priority_review("cold_food", text="missing date"),
    ]

    got = top_complaint_priorities(reviews, "2026-10-05")

    assert got[0]["theme"] == "price"
    assert got[0]["count"] == 2
    assert got[0]["percentage"] == 100.0
    assert got[0]["example"] == "week starts"
    assert got[0]["trend"] is None


def test_priorities_compare_trends_only_with_full_week_coverage():
    reviews = []
    previous_start = date(2026, 9, 28)
    current_start = date(2026, 10, 5)
    for offset in range(7):
        previous_day = (previous_start + timedelta(days=offset)).isoformat()
        current_day = (current_start + timedelta(days=offset)).isoformat()
        reviews.extend([
            priority_review("late_delivery", day=previous_day),
            priority_review("cold_food", day=previous_day),
            priority_review("cold_food", text="extra prior cold", day=previous_day),
            priority_review("late_delivery", day=current_day),
            priority_review("cold_food", day=current_day),
        ])
    reviews.extend([
        priority_review("price", day="2026-09-28"),
        priority_review("price", day="2026-10-05"),
        priority_review("late_delivery", text="extra current late", day="2026-10-05"),
        priority_review("late_delivery", text="extra current late", day="2026-10-05"),
    ])

    got = top_complaint_priorities(reviews, "2026-10-05")

    assert [(item["theme"], item["trend"]) for item in got] == [
        ("late_delivery", "increasing"),
        ("cold_food", "decreasing"),
        ("price", "stable"),
    ]


def test_root_cause_explorer_reports_counts_deduplicates_and_original_evidence(
    monkeypatch,
):
    def reject_classification(texts):
        raise AssertionError("missing labels must be excluded, not inferred")

    monkeypatch.setattr(classifier_module, "classify", reject_classification)
    reviews = [
        {
            "review_id": "R001",
            "text": "Rider roaming across city",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "review_id": "R002",
            "text": "  RIDER   ROAMING ACROSS CITY ",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "review_id": "R003",
            "text": "Rider roaming around city",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "review_id": "R004",
            "text": "Rider roaming across city",
            "theme": "cold_food",
            "sentiment": "negative",
        },
        {
            "review_id": "R005",
            "text": "Rider roaming across city",
            "theme": "late_delivery",
            "sentiment": "positive",
        },
        {"review_id": "R006", "text": "Missing theme label", "sentiment": "negative"},
        {
            "review_id": "R007",
            "text": " ",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "review_id": "R008",
            "text": "Missing sentiment",
            "theme": "late_delivery",
        },
    ]

    got = explore_complaint_patterns(reviews, "late_delivery")

    assert got["total_review_count"] == 8
    assert got["eligible_review_count"] == 2
    assert got["duplicate_review_count"] == 1
    assert got["excluded_review_count"] == 5
    assert (
        got["eligible_review_count"]
        + got["duplicate_review_count"]
        + got["excluded_review_count"]
        == got["total_review_count"]
    )
    assert got["patterns_may_overlap"] is True
    assert "not a confirmed cause" in got["interpretation"]
    assert got["patterns"][0]["count"] == 2
    assert got["patterns"][0]["percentage"] == 100.0
    assert [example["review_id"] for example in got["patterns"][0]["examples"]] == [
        "R001",
        "R003",
    ]
    assert got["patterns"][0]["examples"][0]["text"] == "Rider roaming across city"


def test_root_cause_explorer_groups_related_phrases_and_is_deterministic():
    reviews = [
        {
            "review_id": f"R{index:03d}",
            "text": text,
            "theme": "app_issue",
            "sentiment": "negative",
        }
        for index, text in enumerate([
            "coupon applied discount not given",
            "promo applied discount not given",
            "coupon applied discount not given again",
            "promo applied discount not given again",
        ], start=1)
    ]

    first = explore_complaint_patterns(reviews, "app_issue")
    second = explore_complaint_patterns(reviews, "app_issue")

    assert first == second
    related_pattern = next(
        pattern
        for pattern in first["patterns"]
        if "coupon applied" in pattern["related_phrases"]
        and "promo applied" in pattern["related_phrases"]
    )
    assert related_pattern["count"] == 4
    assert related_pattern["percentage"] == 100.0
    assert [example["review_id"] for example in related_pattern["examples"]] == [
        "R001",
        "R002",
        "R003",
    ]


def test_root_cause_explorer_suppresses_generic_words_and_handles_small_sets():
    generic_reviews = [
        {
            "review_id": "R001",
            "text": "Food was bad",
            "theme": "price",
            "sentiment": "negative",
        },
        {
            "review_id": "R002",
            "text": "The order was bad",
            "theme": "price",
            "sentiment": "negative",
        },
    ]
    generic_result = explore_complaint_patterns(generic_reviews, "price")
    assert generic_result["eligible_review_count"] == 2
    assert generic_result["patterns"] == []

    small_result = explore_complaint_patterns(
        [{
            "text": "Rider roaming across city",
            "theme": "late_delivery",
            "sentiment": "negative",
        }],
        "late_delivery",
    )
    assert small_result["eligible_review_count"] == 1
    assert len(small_result["patterns"]) == 1
    assert small_result["patterns"][0]["count"] == 1
    assert small_result["patterns"][0]["percentage"] == 100.0
    assert small_result["patterns"][0]["examples"][0]["review_id"] is None


def test_root_cause_pattern_percentages_can_overlap():
    reviews = [
        {
            "review_id": "R001",
            "text":             "coupon applied. refund pending",
            "theme": "app_issue",
            "sentiment": "negative",
        },
        {
            "review_id": "R002",
            "text": "coupon applied",
            "theme": "app_issue",
            "sentiment": "negative",
        },
        {
            "review_id": "R003",
            "text": "refund pending",
            "theme": "app_issue",
            "sentiment": "negative",
        },
    ]

    got = explore_complaint_patterns(reviews, "app_issue")

    assert len(got["patterns"]) >= 2
    assert sum(pattern["percentage"] for pattern in got["patterns"]) > 100.0


def test_root_cause_explorer_handles_empty_input_and_invalid_theme():
    assert explore_complaint_patterns([], "price") == {
        "theme": "price",
        "total_review_count": 0,
        "eligible_review_count": 0,
        "duplicate_review_count": 0,
        "excluded_review_count": 0,
        "min_pattern_support": 0,
        "patterns_may_overlap": True,
        "interpretation": "Recurring wording in reviews; not a confirmed cause.",
        "patterns": [],
    }
    with pytest.raises(ValueError):
        explore_complaint_patterns([], "unsupported_theme")
