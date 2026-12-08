"""Pandas helpers for the ReviewPulse dashboard."""
from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import pandas as pd

from reviews import SENTIMENTS, THEMES

CUSTOMER_REVIEW_PATH = Path(__file__).resolve().parent / "data" / "customer_reviews.csv"
CUSTOMER_REVIEW_FIELDS = (
    "review_id",
    "date",
    "text",
    "theme",
    "sentiment",
    "label_source",
)


def load_customer_reviews(path: str | Path = CUSTOMER_REVIEW_PATH) -> list[dict]:
    """Load reviews submitted through the dashboard, if the file exists."""
    customer_path = Path(path)
    if not customer_path.exists():
        return []
    with customer_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            return []
        missing_fields = set(CUSTOMER_REVIEW_FIELDS).difference(reader.fieldnames)
        if missing_fields:
            raise ValueError(
                f"customer review file is missing columns: {', '.join(sorted(missing_fields))}"
            )
        return list(reader)


def save_customer_review(
    text: str,
    theme: str,
    sentiment: str,
    path: str | Path = CUSTOMER_REVIEW_PATH,
    review_date: date | None = None,
) -> str:
    """Append one classified dashboard submission without editing source data."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("review text cannot be empty")
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {THEMES}")
    if sentiment not in SENTIMENTS:
        raise ValueError(f"sentiment must be one of {SENTIMENTS}")

    customer_path = Path(path)
    customer_path.parent.mkdir(parents=True, exist_ok=True)
    exists_with_content = customer_path.exists() and customer_path.stat().st_size > 0
    if exists_with_content:
        load_customer_reviews(customer_path)

    review_id = f"C-{uuid4().hex[:12]}"
    record = {
        "review_id": review_id,
        "date": (review_date or date.today()).isoformat(),
        "text": clean_text,
        "theme": theme,
        "sentiment": sentiment,
        "label_source": "Model prediction",
    }
    with customer_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CUSTOMER_REVIEW_FIELDS)
        if not exists_with_content:
            writer.writeheader()
        writer.writerow(record)
    return review_id


def prepare_review_frame(reviews: list[dict]) -> pd.DataFrame:
    """Create a dashboard frame while retaining original label provenance."""
    frame = pd.DataFrame.from_records(reviews or [])
    for column in ("review_id", "date", "text", "theme", "sentiment"):
        if column not in frame:
            frame[column] = None

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["text"] = frame["text"].fillna("").astype(str)
    display_theme = frame["theme"].where(frame["theme"].isin(THEMES))
    display_sentiment = frame["sentiment"].where(frame["sentiment"].isin(SENTIMENTS))
    saved_predictions = frame.get(
        "label_source", pd.Series("", index=frame.index)
    ).eq("Model prediction")
    frame["original_theme"] = display_theme.mask(saved_predictions)
    frame["original_sentiment"] = display_sentiment.mask(saved_predictions)
    frame["theme"] = display_theme
    frame["sentiment"] = display_sentiment
    frame["is_original_labelled"] = (
        frame["original_theme"].notna() & frame["original_sentiment"].notna()
    )
    frame["label_source"] = "Unlabelled"
    partial_labels = frame["original_theme"].notna() | frame["original_sentiment"].notna()
    frame.loc[partial_labels, "label_source"] = "Partial original labels"
    frame.loc[frame["is_original_labelled"], "label_source"] = "Original"
    frame.loc[saved_predictions, "label_source"] = "Model prediction"
    frame["is_predicted"] = saved_predictions
    return frame


def apply_predictions(
    frame: pd.DataFrame,
    predictions: list[dict],
) -> pd.DataFrame:
    """Fill missing labels in a copy and retain original labels and provenance."""
    result = frame.copy()
    missing_mask = result["theme"].isna() | result["sentiment"].isna()
    missing_indices = result.index[missing_mask]
    if len(predictions) != len(missing_indices):
        raise ValueError("one prediction is required for each row with missing labels")

    for index, prediction in zip(missing_indices, predictions):
        original_theme = result.at[index, "theme"]
        original_sentiment = result.at[index, "sentiment"]
        predicted_theme = prediction.get("theme")
        predicted_sentiment = prediction.get("sentiment")
        if predicted_theme not in THEMES or predicted_sentiment not in SENTIMENTS:
            raise ValueError("classifier returned an unsupported theme or sentiment")

        if pd.isna(original_theme) and predicted_theme in THEMES:
            result.at[index, "theme"] = predicted_theme
        if pd.isna(original_sentiment) and predicted_sentiment in SENTIMENTS:
            result.at[index, "sentiment"] = predicted_sentiment

        if pd.isna(original_theme) and pd.isna(original_sentiment):
            result.at[index, "label_source"] = "Model prediction"
        else:
            result.at[index, "label_source"] = "Original + model prediction"
        result.at[index, "is_predicted"] = True

    return result


def filter_review_frame(
    frame: pd.DataFrame,
    themes: list[str] | tuple[str, ...] | None = None,
    sentiments: list[str] | tuple[str, ...] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Filter reviews by labels and inclusive date boundaries."""
    result = frame.copy()
    if themes is not None:
        selected = set(themes)
        include_unlabelled = "Unlabelled" in selected
        selected_themes = selected.intersection(THEMES)
        mask = result["theme"].isin(selected_themes)
        if include_unlabelled:
            mask |= result["theme"].isna()
        result = result[mask]

    if sentiments is not None:
        selected = set(sentiments)
        include_unlabelled = "Unlabelled" in selected
        selected_sentiments = selected.intersection(SENTIMENTS)
        mask = result["sentiment"].isin(selected_sentiments)
        if include_unlabelled:
            mask |= result["sentiment"].isna()
        result = result[mask]

    if start_date is not None:
        result = result[result["date"].dt.date >= start_date]
    if end_date is not None:
        result = result[result["date"].dt.date <= end_date]
    return result.copy()


def dashboard_metrics(frame: pd.DataFrame) -> dict[str, int]:
    """Return all-row and original-label metrics without counting predictions."""
    labelled = frame[frame["is_original_labelled"]]
    return {
        "total_reviews": len(frame),
        "labelled_reviews": len(labelled),
        "positive_reviews": int((labelled["original_sentiment"] == "positive").sum()),
        "negative_reviews": int((labelled["original_sentiment"] == "negative").sum()),
        "neutral_reviews": int((labelled["original_sentiment"] == "neutral").sum()),
        "supported_themes": int(labelled["original_theme"].nunique()),
    }


def daily_review_volume(
    frame: pd.DataFrame,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Return daily counts with zero-review days retained in the date span."""
    dated = frame[frame["date"].notna()]
    if dated.empty:
        return pd.DataFrame(columns=["date", "count"])

    first = start_date or dated["date"].min().date()
    last = end_date or dated["date"].max().date()
    if first > last:
        return pd.DataFrame(columns=["date", "count"])

    counts = (
        dated.groupby(dated["date"].dt.date)
        .size()
        .reindex(pd.date_range(first, last, freq="D").date, fill_value=0)
    )
    return pd.DataFrame({
        "date": pd.to_datetime(counts.index),
        "count": counts.to_numpy(),
    })


def labelled_review_records(frame: pd.DataFrame) -> list[dict]:
    """Return only originally labelled, dated reviews for report APIs."""
    labelled = frame[
        frame["is_original_labelled"] & frame["date"].notna()
    ]
    return [
        {
            "review_id": row.review_id,
            "date": row.date.date().isoformat(),
            "text": row.text,
            "theme": row.original_theme,
            "sentiment": row.original_sentiment,
        }
        for row in labelled.itertuples(index=False)
    ]


def monday_week_starts(frame: pd.DataFrame) -> list[date]:
    """Return Monday starts covering the dates in the review frame."""
    dated = frame["date"].dropna()
    if dated.empty:
        return []

    first_date = dated.min().date()
    last_date = dated.max().date()
    first_monday = first_date - timedelta(days=first_date.weekday())
    last_monday = last_date - timedelta(days=last_date.weekday())
    return list(pd.date_range(first_monday, last_monday, freq="W-MON").date)
