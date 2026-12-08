from datetime import date

import pandas as pd
import pytest

from dashboard_data import (
    apply_predictions,
    daily_review_volume,
    dashboard_metrics,
    filter_review_frame,
    labelled_review_records,
    load_customer_reviews,
    monday_week_starts,
    prepare_review_frame,
    save_customer_review,
)
from reviews import explore_complaint_patterns, top_complaint_priorities, weekly_report


def _reviews():
    return [
        {
            "review_id": "r1",
            "date": "2026-10-05",
            "text": "Delivery was very late",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "review_id": "r2",
            "date": "2026-10-07",
            "text": "The food was delicious",
            "theme": "cold_food",
            "sentiment": "positive",
        },
        {
            "review_id": "r3",
            "date": "2026-10-08",
            "text": "It was okay",
            "theme": "price",
            "sentiment": "neutral",
        },
        {
            "review_id": "r4",
            "date": "2026-10-10",
            "text": None,
            "theme": None,
            "sentiment": None,
        },
        {
            "review_id": "r5",
            "date": "not-a-date",
            "text": "Invalid label values",
            "theme": "unknown",
            "sentiment": "mixed",
        },
    ]


def test_prepare_frame_metrics_are_based_on_original_labels():
    frame = prepare_review_frame(_reviews())

    assert dashboard_metrics(frame) == {
        "total_reviews": 5,
        "labelled_reviews": 3,
        "positive_reviews": 1,
        "negative_reviews": 1,
        "neutral_reviews": 1,
        "supported_themes": 3,
    }
    assert frame.loc[3, "text"] == ""
    assert frame.loc[4, "theme"] is None or pd.isna(frame.loc[4, "theme"])
    assert frame.loc[4, "label_source"] == "Unlabelled"


def test_predictions_fill_only_missing_labels_and_keep_source_labels():
    frame = prepare_review_frame(_reviews()[:3] + [_reviews()[3]])
    original_labels = frame.loc[0, ["theme", "sentiment"]].tolist()
    predicted = apply_predictions(
        frame,
        [{"theme": "app_issue", "sentiment": "negative"}],
    )

    assert predicted.loc[0, ["theme", "sentiment"]].tolist() == original_labels
    assert predicted.loc[0, "label_source"] == "Original"
    assert predicted.loc[3, "theme"] == "app_issue"
    assert predicted.loc[3, "sentiment"] == "negative"
    assert predicted.loc[3, "label_source"] == "Model prediction"
    assert frame.loc[3, "theme"] is None or pd.isna(frame.loc[3, "theme"])


def test_predictions_require_valid_labels_and_matching_count():
    frame = prepare_review_frame([_reviews()[3]])

    with pytest.raises(ValueError, match="one prediction"):
        apply_predictions(frame, [])
    with pytest.raises(ValueError, match="unsupported"):
        apply_predictions(frame, [{"theme": "not-a-theme", "sentiment": "negative"}])


def test_filters_use_inclusive_dates_and_keep_unlabelled_rows_when_selected():
    frame = prepare_review_frame(_reviews())
    filtered = filter_review_frame(
        frame,
        themes=["late_delivery", "Unlabelled"],
        sentiments=["negative", "Unlabelled"],
        start_date=date(2026, 10, 5),
        end_date=date(2026, 10, 10),
    )

    assert filtered["review_id"].tolist() == ["r1", "r4"]


def test_daily_volume_fills_missing_calendar_days_and_handles_empty_dates():
    frame = prepare_review_frame(_reviews()[:4])
    volume = daily_review_volume(frame, date(2026, 10, 5), date(2026, 10, 10))

    assert volume["count"].tolist() == [1, 0, 1, 1, 0, 1]
    assert daily_review_volume(prepare_review_frame([])).empty
    assert daily_review_volume(frame, date(2026, 10, 10), date(2026, 10, 5)).empty


def test_week_starts_cover_dates_and_labelled_records_exclude_unlabelled_or_undated():
    frame = prepare_review_frame(_reviews())

    assert monday_week_starts(frame) == [date(2026, 10, 5)]
    records = labelled_review_records(frame)
    assert [row["review_id"] for row in records] == ["r1", "r2", "r3"]
    assert all(row["theme"] != "unknown" for row in records)


def test_original_label_records_integrate_with_existing_report_apis():
    reviews = [{
        "review_id": "r1",
        "date": "2026-10-05",
        "text": "The delivery was very late",
        "theme": "late_delivery",
        "sentiment": "negative",
    }, {
        "review_id": "r2",
        "date": "2026-10-05",
        "text": "The app failed",
        "theme": None,
        "sentiment": None,
    }]
    records = labelled_review_records(prepare_review_frame(reviews))

    assert weekly_report(records, "2026-10-05") == [
        {"theme": "late_delivery", "count": 1, "example": "The delivery was very late"}
    ]
    assert top_complaint_priorities(records, "2026-10-05")[0]["theme"] == "late_delivery"
    patterns = explore_complaint_patterns(records, "late_delivery")
    assert patterns["total_review_count"] == 1
    assert patterns["eligible_review_count"] == 1


def test_customer_reviews_save_separately_and_keep_model_provenance(tmp_path):
    customer_file = tmp_path / "customer_reviews.csv"
    review_id = save_customer_review(
        "  The app crashed during payment  ",
        "app_issue",
        "negative",
        path=customer_file,
        review_date=date(2026, 12, 8),
    )

    saved = load_customer_reviews(customer_file)
    assert len(saved) == 1
    assert saved[0] == {
        "review_id": review_id,
        "date": "2026-12-08",
        "text": "The app crashed during payment",
        "theme": "app_issue",
        "sentiment": "negative",
        "label_source": "Model prediction",
    }
    second_id = save_customer_review(
        "The delivery was late",
        "late_delivery",
        "negative",
        path=customer_file,
        review_date=date(2026, 12, 8),
    )
    assert second_id != review_id
    assert len(load_customer_reviews(customer_file)) == 2

    frame = prepare_review_frame(_reviews()[:1] + saved)
    assert frame.loc[1, "theme"] == "app_issue"
    assert frame.loc[1, "sentiment"] == "negative"
    assert frame.loc[1, "label_source"] == "Model prediction"
    assert not frame.loc[1, "is_original_labelled"]
    assert dashboard_metrics(frame)["labelled_reviews"] == 1


def test_customer_review_save_validates_text_and_labels(tmp_path):
    customer_file = tmp_path / "customer_reviews.csv"

    with pytest.raises(ValueError, match="text cannot be empty"):
        save_customer_review("", "app_issue", "negative", path=customer_file)
    with pytest.raises(ValueError, match="theme must be"):
        save_customer_review("Review", "invalid", "negative", path=customer_file)
    with pytest.raises(ValueError, match="sentiment must be"):
        save_customer_review("Review", "app_issue", "mixed", path=customer_file)
    assert not customer_file.exists()
