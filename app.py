"""ReviewPulse: interactive customer feedback dashboard."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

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
from reviews import (
    SENTIMENTS,
    THEMES,
    classify,
    explore_complaint_patterns,
    load_reviews,
    top_complaint_priorities,
    weekly_report,
)

TEAL = "#0F9D9A"
SENTIMENT_COLORS = {
    "positive": "#14B8A6",
    "negative": "#EF6B73",
    "neutral": "#7C8CA5",
}
THEME_COLORS = {
    "late_delivery": "#2F80ED",
    "cold_food": "#0F9D9A",
    "wrong_item": "#F2994A",
    "rude_staff": "#9B51E0",
    "price": "#EB5757",
    "app_issue": "#56CCF2",
    "other": "#A0AEC0",
}
UNLABELLED = "Unlabelled"


st.set_page_config(
    page_title="ReviewPulse | Customer Feedback Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #F4F7FB; }
    [data-testid="stHeader"] { background: rgba(244,247,251,.9); }
    [data-testid="stSidebar"] { background: #10243A; }
    [data-testid="stSidebar"] * { color: #E8F0F7; }
    [data-testid="stSidebar"] [data-baseweb="select"] * { color: #172B3F; }
    [data-testid="stMetric"] {
      background: #FFFFFF; border: 1px solid #E5EBF2; border-radius: 14px;
      padding: 16px 18px; box-shadow: 0 3px 12px rgba(16,36,58,.04);
    }
    [data-testid="stMetricLabel"] { color: #64748B; }
    [data-testid="stMetricValue"] { color: #10243A; }
    h1, h2, h3 { color: #10243A; letter-spacing: -.02em; }
    .rp-tagline { color: #62748A; margin-top: -.5rem; }
    .rp-note { color: #64748B; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_review_frame() -> pd.DataFrame:
    return prepare_review_frame(load_reviews() + load_customer_reviews())


@st.cache_data(show_spinner=False)
def cached_classify(texts: tuple[str, ...]) -> list[dict]:
    return classify(list(texts))


def _chart_style(fig, height: int = 340):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=40, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#34465A", family="Arial, sans-serif"),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#E8EDF3", zeroline=False)
    return fig


def _empty_chart(message: str = "No reviews match these filters."):
    st.info(message)


def _originally_labelled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["is_original_labelled"]].copy()


def _sentiment_counts(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
    return pd.DataFrame({"sentiment": SENTIMENTS, "reviews": counts.to_numpy()})


def _sentiment_donut(frame: pd.DataFrame, title: str):
    if frame.empty:
        _empty_chart()
        return
    fig = px.pie(
        _sentiment_counts(frame),
        names="sentiment",
        values="reviews",
        hole=0.68,
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        title=title,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(_chart_style(fig, 360), width="stretch")


def _theme_bar(frame: pd.DataFrame, title: str):
    if frame.empty:
        _empty_chart()
        return
    counts = (
        frame["theme"].value_counts()
        .reindex(THEMES, fill_value=0)
        .rename_axis("theme")
        .reset_index(name="reviews")
    )
    counts = counts[counts["reviews"] > 0]
    fig = px.bar(
        counts,
        x="theme",
        y="reviews",
        color="theme",
        color_discrete_map=THEME_COLORS,
        title=title,
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(_chart_style(fig), width="stretch")


def _theme_sentiment_chart(frame: pd.DataFrame, title: str):
    if frame.empty:
        _empty_chart()
        return
    pivot = pd.crosstab(frame["theme"], frame["sentiment"])
    pivot = pivot.reindex(index=THEMES, columns=SENTIMENTS, fill_value=0)
    chart_data = pivot.rename_axis("theme").reset_index().melt(
        id_vars="theme", var_name="sentiment", value_name="reviews"
    )
    chart_data = chart_data[chart_data["reviews"] > 0]
    fig = px.bar(
        chart_data,
        x="theme",
        y="reviews",
        color="sentiment",
        barmode="stack",
        color_discrete_map=SENTIMENT_COLORS,
        title=title,
        category_orders={"sentiment": list(SENTIMENTS), "theme": list(THEMES)},
    )
    st.plotly_chart(_chart_style(fig), width="stretch")


def _volume_chart(frame: pd.DataFrame, start: date | None, end: date | None, title: str):
    volumes = daily_review_volume(frame, start, end)
    if volumes.empty:
        _empty_chart("No dated reviews are available for this period.")
        return
    fig = px.line(
        volumes,
        x="date",
        y="count",
        markers=True,
        title=title,
        labels={"date": "Date", "count": "Reviews"},
        color_discrete_sequence=[TEAL],
    )
    st.plotly_chart(_chart_style(fig), width="stretch")


def _sentiment_trend_chart(frame: pd.DataFrame, title: str):
    dated = frame[frame["date"].notna()].copy()
    if dated.empty:
        _empty_chart("No dated, originally labelled reviews match these filters.")
        return
    dated["day"] = dated["date"].dt.date
    trend = dated.groupby(["day", "sentiment"]).size().reset_index(name="reviews")
    fig = px.line(
        trend,
        x="day",
        y="reviews",
        color="sentiment",
        markers=True,
        title=title,
        color_discrete_map=SENTIMENT_COLORS,
        category_orders={"sentiment": list(SENTIMENTS)},
    )
    st.plotly_chart(_chart_style(fig), width="stretch")


def _week_selector(frame: pd.DataFrame, key: str) -> date | None:
    weeks = monday_week_starts(frame)
    if not weeks:
        st.info("No review dates are available for weekly reporting.")
        return None
    return st.selectbox(
        "Reporting week (Monday start)",
        options=weeks,
        index=len(weeks) - 1,
        format_func=lambda value: f"{value.isoformat()} to {(value + timedelta(days=6)).isoformat()}",
        key=key,
    )


def _priority_cards(priorities: list[dict]):
    if not priorities:
        st.info("No negative complaint priorities were found for this period.")
        return
    for row in priorities:
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.subheader(row["theme"].replace("_", " ").title())
                st.write(row["example"] or "No representative review available.")
                st.caption(f"Suggested action: {row['action']}")
            with right:
                st.metric("Negative reviews", row["count"])
                st.metric("Share of negative reviews", f"{row['percentage']:.1f}%")
                st.caption(f"Trend: {row['trend'] or 'Unavailable'}")


def _pattern_explorer(reviews: list[dict], theme: str, top_n: int):
    result = explore_complaint_patterns(reviews, theme, top_n=top_n)
    st.caption(
        "These are recurring text patterns in negative reviews, not confirmed "
        "operational root causes. Pattern groups can overlap."
    )
    count_columns = st.columns(4)
    count_columns[0].metric("Rows examined", result["total_review_count"])
    count_columns[1].metric("Eligible reviews", result["eligible_review_count"])
    count_columns[2].metric("Exact duplicates", result["duplicate_review_count"])
    count_columns[3].metric("Excluded rows", result["excluded_review_count"])
    if not result["patterns"]:
        st.info("There is not enough eligible review text to surface a pattern.")
        return
    for pattern in result["patterns"]:
        with st.container(border=True):
            st.subheader(pattern["pattern"].capitalize())
            st.write(
                f"Supported by **{pattern['count']}** distinct eligible reviews "
                f"(**{pattern['percentage']:.1f}%**)."
            )
            st.caption("Related phrases: " + ", ".join(pattern["related_phrases"]))
            for example in pattern["examples"]:
                review_id = example["review_id"] or "ID unavailable"
                st.markdown(f"- **{review_id}:** {example['text']}")


try:
    reviews_frame = get_review_frame()
except FileNotFoundError:
    st.error(
        "The dataset was not found. Generate `data/reviews.csv` with the "
        "challenge-provided data generator, then reload ReviewPulse."
    )
    st.stop()

if st.session_state.pop("extend_date_filter_for_saved_review", False):
    dated_reviews = reviews_frame["date"].dropna()
    if not dated_reviews.empty:
        minimum_date = dated_reviews.min().date()
        maximum_date = dated_reviews.max().date()
        current_range = st.session_state.get("global_date_range")
        current_start = (
            current_range[0]
            if isinstance(current_range, (tuple, list))
            and len(current_range) == 2
            and minimum_date <= current_range[0] <= maximum_date
            else minimum_date
        )
        st.session_state["global_date_range"] = (current_start, maximum_date)

with st.sidebar:
    st.markdown("## ReviewPulse")
    st.caption("Customer Feedback Intelligence Platform")
    st.divider()
    page = st.radio(
        "Navigate",
        (
            "Overview",
            "Complaint Priorities",
            "Pattern Explorer",
            "Sentiment Analysis",
            "Weekly Trends",
            "Review Explorer",
        ),
    )
    st.divider()
    st.markdown("### Filters")
    theme_options = [UNLABELLED, *THEMES]
    sentiment_options = [UNLABELLED, *SENTIMENTS]
    selected_themes = st.multiselect(
        "Theme",
        options=theme_options,
        default=theme_options,
        key="global_themes",
    )
    selected_sentiments = st.multiselect(
        "Sentiment",
        options=sentiment_options,
        default=sentiment_options,
        key="global_sentiments",
    )
    dates = reviews_frame["date"].dropna()
    start_date = end_date = None
    if not dates.empty:
        minimum_date = dates.min().date()
        maximum_date = dates.max().date()
        date_input_options = {
            "min_value": minimum_date,
            "max_value": maximum_date,
            "key": "global_date_range",
        }
        if "global_date_range" not in st.session_state:
            date_input_options["value"] = (minimum_date, maximum_date)
        selection = st.date_input("Date range", **date_input_options)
        if isinstance(selection, (tuple, list)):
            if len(selection) == 2:
                start_date, end_date = selection
            elif len(selection) == 1:
                start_date = end_date = selection[0]
        elif isinstance(selection, date):
            start_date = end_date = selection
    st.divider()
    classify_unlabelled = st.checkbox(
        "Classify unlabelled reviews",
        value=False,
        help="Predictions are shown only in Review Explorer and are marked as model predictions.",
    )
    st.caption(
        "Dashboard metrics use original labels only. The prediction option "
        "does not change source data or evaluation results."
    )

filtered_frame = filter_review_frame(
    reviews_frame,
    themes=selected_themes,
    sentiments=selected_sentiments,
    start_date=start_date,
    end_date=end_date,
)
filtered_labelled = _originally_labelled(filtered_frame)
original_records = labelled_review_records(reviews_frame)
metrics = dashboard_metrics(reviews_frame)


if page == "Overview":
    st.title("ReviewPulse")
    st.markdown(
        '<p class="rp-tagline">Customer Feedback Intelligence Platform</p>',
        unsafe_allow_html=True,
    )
    st.write(
        "A clear view of customer feedback, supported complaint themes, and "
        "weekly service signals."
    )
    st.caption("Summary metrics below use all reviews and original labels; charts follow sidebar filters.")
    metric_values = [
        ("Total reviews", metrics["total_reviews"]),
        ("Labelled reviews", metrics["labelled_reviews"]),
        ("Positive", metrics["positive_reviews"]),
        ("Negative", metrics["negative_reviews"]),
        ("Neutral", metrics["neutral_reviews"]),
        ("Supported themes", metrics["supported_themes"]),
    ]
    metric_columns = st.columns(len(metric_values))
    for column, (label, value) in zip(metric_columns, metric_values):
        column.metric(label, f"{value:,}")

    left, right = st.columns(2)
    with left:
        _sentiment_donut(filtered_labelled, "Sentiment distribution")
    with right:
        _theme_bar(filtered_labelled, "Originally labelled reviews by theme")
    left, right = st.columns(2)
    with left:
        _theme_sentiment_chart(filtered_labelled, "Theme versus sentiment")
    with right:
        _volume_chart(reviews_frame, start_date, end_date, "Review volume over time")

elif page == "Complaint Priorities":
    st.title("Top 3 Complaint Priorities")
    st.write("Priorities are ranked by negative-review counts using the existing report function.")
    week_start = _week_selector(reviews_frame, "priority_week")
    if week_start:
        priorities = top_complaint_priorities(original_records, week_start.isoformat())
        _priority_cards(priorities)
        if priorities and all(row["trend"] is None for row in priorities):
            st.caption(
                "Week-over-week trends are unavailable because complete daily "
                "date coverage is required in both comparison weeks."
            )

elif page == "Pattern Explorer":
    st.title("Complaint Pattern Explorer")
    st.write("Explore repeated phrases within originally labelled negative reviews.")
    selected_theme = st.selectbox("Complaint theme", options=THEMES)
    top_n = st.slider("Patterns to display", min_value=1, max_value=10, value=5)
    _pattern_explorer(original_records, selected_theme, top_n)

elif page == "Sentiment Analysis":
    st.title("Sentiment Analysis")
    st.caption("Charts use originally labelled reviews and the selected sidebar filters.")
    left, right = st.columns(2)
    with left:
        _sentiment_donut(filtered_labelled, "Sentiment distribution")
    with right:
        _theme_sentiment_chart(filtered_labelled, "Sentiment by theme")
    _sentiment_trend_chart(filtered_labelled, "Sentiment trends over time")

elif page == "Weekly Trends":
    st.title("Weekly Trends")
    week_start = _week_selector(reviews_frame, "weekly_trends_week")
    if week_start:
        week_end = week_start + timedelta(days=6)
        week_all = reviews_frame[
            reviews_frame["date"].dt.date.between(week_start, week_end)
        ].copy()
        week_labelled = _originally_labelled(week_all)
        week_records = labelled_review_records(week_labelled)
        week_volume = len(week_all)
        st.caption("Weekly report and sentiment summaries use original labels only.")
        columns = st.columns(3)
        columns[0].metric("Reviews this week", week_volume)
        columns[1].metric("Originally labelled", len(week_labelled))
        columns[2].metric(
            "Negative labelled",
            int((week_labelled["original_sentiment"] == "negative").sum()),
        )
        left, right = st.columns(2)
        with left:
            _volume_chart(
                reviews_frame,
                week_start,
                week_end,
                "Daily review volume",
            )
        with right:
            _sentiment_donut(week_labelled, "Weekly sentiment distribution")

        report = weekly_report(week_records, week_start.isoformat())
        st.subheader("Weekly complaint summary")
        if report:
            st.dataframe(pd.DataFrame(report), hide_index=True, width="stretch")
        else:
            st.info("No supported negative complaint themes were reported this week.")

        priorities = top_complaint_priorities(original_records, week_start.isoformat())
        st.subheader("Changes in negative complaint themes")
        if priorities:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Theme": row["theme"],
                            "Negative reviews": row["count"],
                            "Trend": row["trend"] or "Unavailable",
                        }
                        for row in priorities
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            if all(row["trend"] is None for row in priorities):
                st.caption("Trends are not shown when either week lacks complete daily date coverage.")
        else:
            st.info("No negative complaint themes are available for trend comparison.")

        st.subheader("Emerging negative text patterns")
        if report:
            pattern_theme = st.selectbox(
                "Theme to explore",
                options=[row["theme"] for row in report],
                key="weekly_pattern_theme",
            )
            _pattern_explorer(week_records, pattern_theme, top_n=3)
        else:
            st.caption("No eligible weekly complaint data is available to explore.")

elif page == "Review Explorer":
    st.title("Review Explorer")
    st.write("Search and inspect reviews, with label provenance visible for each row.")
    st.subheader("Add a customer review")
    st.caption(
        "The existing classifier will predict its theme and sentiment. "
        "The review is saved locally in `data/customer_reviews.csv`; "
        "`data/reviews.csv` is left unchanged."
    )
    with st.form("add_customer_review", clear_on_submit=True):
        new_review_text = st.text_area(
            "Customer review",
            placeholder="Example: The delivery arrived late and the food was cold.",
            max_chars=5000,
        )
        submit_review = st.form_submit_button("Classify and save review")

    if submit_review:
        if not new_review_text.strip():
            st.warning("Enter review text before submitting.")
        else:
            prediction = classify([new_review_text.strip()])[0]
            try:
                saved_review_id = save_customer_review(
                    new_review_text,
                    prediction["theme"],
                    prediction["sentiment"],
                )
            except OSError as error:
                st.error(f"Could not save this review: {error}")
            else:
                st.session_state["last_saved_customer_review"] = {
                    "review_id": saved_review_id,
                    "text": new_review_text.strip(),
                    "theme": prediction["theme"],
                    "sentiment": prediction["sentiment"],
                }
                st.session_state["extend_date_filter_for_saved_review"] = True
                get_review_frame.clear()
                st.rerun()

    saved_review = st.session_state.get("last_saved_customer_review")
    if saved_review:
        st.success(
            f"Saved {saved_review['review_id']} — predicted theme: "
            f"{saved_review['theme']}; sentiment: {saved_review['sentiment']}."
        )

    display_frame = reviews_frame
    if classify_unlabelled:
        missing_mask = display_frame["theme"].isna() | display_frame["sentiment"].isna()
        missing_texts = tuple(display_frame.loc[missing_mask, "text"].tolist())
        if missing_texts:
            with st.spinner(f"Classifying {len(missing_texts):,} unlabelled or partially labelled reviews..."):
                predictions = cached_classify(missing_texts)
            display_frame = apply_predictions(display_frame, predictions)
        st.info("Predictions are model-generated and remain separate from original evaluation labels.")

    review_frame = filter_review_frame(
        display_frame,
        themes=selected_themes,
        sentiments=selected_sentiments,
        start_date=start_date,
        end_date=end_date,
    )
    query = st.text_input("Search review text")
    if query.strip():
        review_frame = review_frame[
            review_frame["text"].str.contains(query.strip(), case=False, regex=False)
        ]
    st.caption(f"Showing {len(review_frame):,} of {len(display_frame):,} reviews.")
    table = review_frame[
        ["review_id", "date", "text", "theme", "sentiment", "label_source"]
    ].rename(
        columns={
            "review_id": "Review ID",
            "date": "Date",
            "text": "Review text",
            "theme": "Theme",
            "sentiment": "Sentiment",
            "label_source": "Label source",
        }
    )
    if not table.empty:
        table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(table, hide_index=True, width="stretch")

