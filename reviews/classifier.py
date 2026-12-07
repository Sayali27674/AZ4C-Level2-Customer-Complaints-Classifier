
"""Theme and sentiment classification for TiffinRocket reviews."""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import lru_cache
from math import ceil
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

THEMES = (
    "late_delivery", "cold_food", "wrong_item",
    "rude_staff", "price", "app_issue", "other"
)
SENTIMENTS = ("positive", "negative", "neutral")


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Common expressions for each complaint category.
# These rules also help with obvious cases and common spelling variations.
THEME_PATTERNS = {
    "late_delivery": [
        r"\blate\b", r"\bdelayed?\b", r"\bdelay\b",
        r"\bslow delivery\b", r"\btook too long\b",
        r"\bnot delivered\b", r"\bnever arrived\b",
        r"\bwaited\b", r"\bminutes? late\b",
        r"\bhours? late\b", r"\bdelivery time\b",
    ],
    "cold_food": [
        r"\bcold\b", r"\bice cold\b", r"\bnot hot\b",
        r"\bthanda\b", r"\bthandi\b", r"\bgaram nahi\b",
        r"\bfood was not warm\b", r"\bfood was cold\b",
    ],
    "wrong_item": [
        r"\bwrong item\b", r"\bwrong order\b",
        r"\bmissing\b", r"\bforgot\b", r"\bnot received\b",
        r"\bincorrect item\b", r"\bwrong food\b",
        r"\bmissing item\b", r"\bmissing items\b",
        r"\bsubstitut(ed|ion)\b",
    ],
    "rude_staff": [
        r"\brude\b", r"\bshouted\b", r"\byelled\b",
        r"\bbehav(e|ed|iour)\b", r"\bdisrespectful\b",
        r"\bdriver was abusive\b", r"\bstaff was abusive\b",
        r"\brefused to come\b", r"\bmisbehav(ed|iour)\b",
    ],
    "price": [
        r"\bexpensive\b", r"\boverpriced\b", r"\boverprice\b",
        r"\bprice\b", r"\bcost\b", r"\bcharges?\b",
        r"\bfee(s)?\b", r"\btoo much\b", r"\bhighly priced\b",
        r"\bnot worth\b", r"\bhidden charges\b",
    ],
    "app_issue": [
        r"\bapp\b", r"\bcrash(ed|es)?\b", r"\bbug(s|gy)?\b",
        r"\bpayment failed\b", r"\bpayment issue\b",
        r"\bnot working\b", r"\blogin\b", r"\bloading\b",
        r"\bcheckout\b", r"\bwebsite\b", r"\berror\b",
        r"\bglitch(es)?\b",
    ],
}

NEGATIVE_WORDS = (
    "bad", "worst", "terrible", "horrible", "awful", "disappointed",
    "disgusting", "pathetic", "useless", "poor", "waste", "bekaar",
    "bekar", "problem", "issue", "unacceptable", "angry", "annoying",
    "frustrating", "late", "cold", "wrong", "missing", "rude",
    "expensive", "overpriced", "crashed", "failed", "refused",
    "never", "not worth", "too much"
)

POSITIVE_WORDS = (
    "good", "great", "excellent", "amazing", "awesome", "delicious",
    "loved", "love", "perfect", "fresh", "tasty", "wonderful",
    "fantastic", "best", "happy", "satisfied", "yummy", "nice"
)


def _clean(text: str) -> str:
    text = str(text or "").lower()
    text = text.replace("₹", " rupees ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _rule_themes(text: str) -> list[tuple[int, str]]:
    """Return supported complaint categories in order of first mention."""
    cleaned = _clean(text)
    matches = []

    for theme, patterns in THEME_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, cleaned)
            if match:
                matches.append((match.start(), theme))
                break

    matches.sort(key=lambda item: item[0])
    return matches


def _rule_theme(text: str) -> str | None:
    """Return the first clearly mentioned complaint category."""
    matches = _rule_themes(text)
    return matches[0][1] if matches else None


def _rule_sentiment(text: str) -> str | None:
    cleaned = _clean(text)

    # Strong negative signals, including common sarcastic expressions.
    sarcastic = (
        "thanks a lot", "great only", "great job", "just great",
        "love waiting", "wonderful service", "what a joke",
        "very helpful", "amazing service"
    )
    if any(phrase in cleaned for phrase in sarcastic):
        if any(word in cleaned for word in ("late", "delay", "crash", "wrong", "cold", "rude")):
            return "negative"

    negative_count = sum(
        1 for word in NEGATIVE_WORDS
        if re.search(r"\b" + re.escape(word) + r"\b", cleaned)
    )
    positive_count = sum(
        1 for word in POSITIVE_WORDS
        if re.search(r"\b" + re.escape(word) + r"\b", cleaned)
    )

    if negative_count > positive_count:
        return "negative"
    if positive_count > negative_count:
        return "positive"
    return None


@lru_cache(maxsize=1)
def _models():
    """Train two text classifiers using the labelled starter dataset."""
    rows = load_reviews()

    theme_rows = [
        row for row in rows
        if row.get("text") and row.get("theme") in THEMES
    ]
    sentiment_rows = [
        row for row in rows
        if row.get("text") and row.get("sentiment") in SENTIMENTS
    ]

    def make_model():
        features = FeatureUnion([
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2),
                sublinear_tf=True, strip_accents="unicode"
            )),
            ("char", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5),
                sublinear_tf=True, min_df=1
            )),
        ])
        return features

    theme_model = None
    if len(theme_rows) >= 10 and len({r["theme"] for r in theme_rows}) >= 2:
        features = make_model()
        x = [r["text"] for r in theme_rows]
        y = [r["theme"] for r in theme_rows]
        classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced",
            random_state=42
        )
        classifier.fit(features.fit_transform(x), y)
        theme_model = (features, classifier)

    sentiment_model = None
    if len(sentiment_rows) >= 10 and len({r["sentiment"] for r in sentiment_rows}) >= 2:
        features = make_model()
        x = [r["text"] for r in sentiment_rows]
        y = [r["sentiment"] for r in sentiment_rows]
        matrix = features.fit_transform(x)
        classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced",
            random_state=42
        )
        classifier.fit(matrix, y)
        sentiment_model = (features, classifier)

    return theme_model, sentiment_model


def classify(texts: list[str]) -> list[dict]:
    """Return one theme and sentiment prediction for each text."""
    if not texts:
        return []

    theme_model, sentiment_model = _models()
    results = []

    for original in texts:
        text = str(original or "")

        # Predict using the trained models when available.
        theme = "other"
        if theme_model:
            features, model = theme_model
            theme = str(model.predict(features.transform([text]))[0])

        sentiment = "neutral"
        if sentiment_model:
            features, model = sentiment_model
            sentiment = str(model.predict(features.transform([text]))[0])

        # Use rules only when the labelled data cannot train a model.
        rule_themes = _rule_themes(text)
        if rule_themes and (not theme_model or len(rule_themes) > 1):
            theme = rule_themes[0][1]

        # Keep a deterministic fallback for the same no-model case.
        rule_sentiment = _rule_sentiment(text)
        if rule_sentiment and not sentiment_model:
            sentiment = rule_sentiment

        if theme not in THEMES:
            theme = "other"
        if sentiment not in SENTIMENTS:
            sentiment = "neutral"

        results.append({
            "theme": theme,
            "sentiment": sentiment
        })

    return results


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the three most frequent negative complaint themes in a week."""
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    counts = Counter()
    examples = {}
    example_dates = {}

    # Keep original list position to resolve same-date example ties.
    for position, review in enumerate(reviews):
        review_date = date.fromisoformat(review["date"])

        if not start <= review_date <= end:
            continue

        theme, sentiment = _review_labels(review)

        if sentiment != "negative" or theme == "other":
            continue

        if theme not in THEMES:
            continue

        counts[theme] += 1

        current_key = (review_date, position)
        if theme not in example_dates or current_key < example_dates[theme]:
            example_dates[theme] = current_key
            examples[theme] = review.get("text", "")

    ordered_themes = sorted(
        counts,
        key=lambda theme: (-counts[theme], theme)
    )[:3]

    return [
        {
            "theme": theme,
            "count": counts[theme],
            "example": examples[theme]
        }
        for theme in ordered_themes
    ]


_THEME_ACTIONS = {
    "late_delivery": "Review delivery routes and peak-hour rider capacity.",
    "cold_food": "Check food packaging and handoff timing to preserve temperature.",
    "wrong_item": "Audit order assembly and verify items before dispatch.",
    "rude_staff": "Review service feedback and reinforce staff conduct training.",
    "price": "Review fees and pricing transparency with customers.",
    "app_issue": "Investigate app errors, payments, and checkout reliability.",
}


def _review_labels(review: dict) -> tuple[str, str]:
    theme = review.get("theme")
    sentiment = review.get("sentiment")

    if theme not in THEMES or sentiment not in SENTIMENTS:
        prediction = classify([review.get("text", "")])[0]
        if theme not in THEMES:
            theme = prediction["theme"]
        if sentiment not in SENTIMENTS:
            sentiment = prediction["sentiment"]

    return theme, sentiment


def _review_date(review: dict) -> date | None:
    value = review.get("date")
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def top_complaint_priorities(
    reviews: list[dict],
    week_start: str | None = None,
) -> list[dict]:
    """Rank the top negative complaint themes and optionally compare weeks.

    When ``week_start`` is provided, counts and percentage shares cover that
    seven-day window. Trend values are ``None`` unless both the current and
    previous windows have at least one dated review on every day.
    """
    start = date.fromisoformat(week_start) if week_start else None
    end = start + timedelta(days=6) if start else None
    current_counts = Counter()
    total_negative = 0
    examples = {}
    dated_reviews = []

    for review in reviews:
        review_date = _review_date(review)
        if review_date:
            dated_reviews.append(review_date)

        if start and (review_date is None or not start <= review_date <= end):
            continue

        theme, sentiment = _review_labels(review)
        if sentiment != "negative":
            continue

        total_negative += 1
        if theme == "other":
            continue

        current_counts[theme] += 1
        if theme not in examples:
            examples[theme] = review.get("text", "")

    if not current_counts:
        return []

    ordered_themes = sorted(
        current_counts,
        key=lambda theme: (-current_counts[theme], theme),
    )[:3]

    previous_counts = Counter()
    trends_available = False
    if start:
        previous_start = start - timedelta(days=7)
        current_coverage = {
            (review_date - start).days
            for review_date in dated_reviews
            if start <= review_date <= end
        }
        previous_coverage = {
            (review_date - previous_start).days
            for review_date in dated_reviews
            if previous_start <= review_date < start
        }
        trends_available = (
            len(current_coverage) == 7 and len(previous_coverage) == 7
        )

        if trends_available:
            for review in reviews:
                review_date = _review_date(review)
                if review_date is None or not previous_start <= review_date < start:
                    continue
                theme, sentiment = _review_labels(review)
                if sentiment == "negative" and theme != "other":
                    previous_counts[theme] += 1

    priorities = []
    for theme in ordered_themes:
        count = current_counts[theme]
        previous_count = previous_counts[theme]
        trend = None
        if trends_available:
            if count > previous_count:
                trend = "increasing"
            elif count < previous_count:
                trend = "decreasing"
            else:
                trend = "stable"

        priorities.append({
            "theme": theme,
            "count": count,
            "percentage": round(count / total_negative * 100, 1),
            "example": examples[theme],
            "action": _THEME_ACTIONS[theme],
            "trend": trend,
        })

    return priorities


_ROOT_CAUSE_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | frozenset("""
across amazing app average bad baad badtameezi bhai bekaar bekar biryani
burger butter came campus chicken bakwas charge charges cheap city code cold
costly crash crashed crashes customer customers dal disappointed failed family
failure failing
decent delay delayed delivery delicious dinner dosa done expensive experience
fee fees fix food fries ghar good great hai happy hi honestly home hostel hour
hours item items job ke kya late last love loved lunch masala missing min
itna khana minute minutes mins momos month money nahi nice night order ordered
ordering orders paneer partner pathetic payment perfect paisa pieces pizza
please price prices problem
reached ridiculous rider riders road rs rude rupees seriously service small
speed staff star tasty thank thanks theek thanda thoda thali third tiffinrocket
time times today took uninstalling usually value very well whole working worth
wrong wow worst yaar aaya abhi gaya ho raha tha bhaji hakka noodles pav roll
shawarma veg
""".split())


def _normalize_review_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def explore_complaint_patterns(
    reviews: list[dict],
    theme: str,
    top_n: int = 5,
) -> dict:
    """Find recurring text patterns in labelled negative reviews for a theme.

    The result is descriptive evidence, not a claim about operational causes.
    Exact normalized duplicate texts are excluded from support statistics.
    """
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {THEMES}")
    if not isinstance(top_n, int) or top_n < 0:
        raise ValueError("top_n must be a non-negative integer")

    source_reviews = reviews or []
    eligible_reviews = []
    seen_texts = set()
    duplicate_count = 0
    excluded_count = 0

    for review in source_reviews:
        if not isinstance(review, dict):
            excluded_count += 1
            continue

        text = review.get("text")
        if (
            review.get("theme") != theme
            or review.get("sentiment") != "negative"
            or not isinstance(text, str)
            or not text.strip()
        ):
            excluded_count += 1
            continue

        normalized = _normalize_review_text(text)
        if normalized in seen_texts:
            duplicate_count += 1
            continue

        seen_texts.add(normalized)
        eligible_reviews.append({
            "review_id": review.get("review_id"),
            "text": text,
        })

    min_support = (
        0
        if not eligible_reviews
        else 1
        if len(eligible_reviews) < 5
        else max(2, ceil(len(eligible_reviews) * 0.05))
    )
    result = {
        "theme": theme,
        "total_review_count": len(source_reviews),
        "eligible_review_count": len(eligible_reviews),
        "duplicate_review_count": duplicate_count,
        "excluded_review_count": excluded_count,
        "min_pattern_support": min_support,
        "patterns_may_overlap": True,
        "interpretation": "Recurring wording in reviews; not a confirmed cause.",
        "patterns": [],
    }

    if not eligible_reviews or top_n == 0:
        return result

    documents = []
    document_reviews = []
    for review_index, review in enumerate(eligible_reviews):
        segments = [
            segment.strip()
            for segment in re.split(r"(?<=[.!?;])\s+|[\r\n]+", review["text"])
            if segment.strip()
        ]
        documents.extend(segments)
        document_reviews.extend([review_index] * len(segments))

    has_terms = any(
        token not in _ROOT_CAUSE_STOP_WORDS
        for document in documents
        for token in re.findall(r"(?u)\b[a-zA-Z][a-zA-Z]+\b", document.casefold())
    )
    if not has_terms:
        return result

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words=sorted(_ROOT_CAUSE_STOP_WORDS),
        strip_accents="unicode",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )
    matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()

    term_documents = defaultdict(set)
    term_scores = Counter()
    for segment_index in range(matrix.shape[0]):
        row = matrix.getrow(segment_index)
        for feature_index, score in zip(row.indices, row.data):
            term = str(feature_names[feature_index])
            term_documents[term].add(document_reviews[segment_index])
            term_scores[term] += float(score)

    candidates = [
        term for term, matched_documents in term_documents.items()
        if len(matched_documents) >= min_support
    ]
    candidates.sort(
        key=lambda term: (
            -len(term_documents[term]),
            -term_scores[term],
            term,
        )
    )
    candidates = candidates[:100]

    parents = list(range(len(candidates)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    token_sets = [set(term.split()) for term in candidates]
    for first in range(len(candidates)):
        for second in range(first + 1, len(candidates)):
            if len(token_sets[first]) < 2 or len(token_sets[second]) < 2:
                continue
            shared = len(token_sets[first] & token_sets[second])
            similarity = shared / len(token_sets[first] | token_sets[second])
            if similarity >= 0.5:
                union(first, second)

    groups = defaultdict(list)
    for index, term in enumerate(candidates):
        groups[find(index)].append(term)

    patterns = []
    for terms in groups.values():
        matched_documents = set().union(*(term_documents[term] for term in terms))
        ordered_terms = sorted(
            terms,
            key=lambda term: (
                -len(term_documents[term]),
                -len(term.split()),
                -term_scores[term],
                term,
            ),
        )
        representative = ordered_terms[0]
        example_indices = sorted(matched_documents)[:3]
        patterns.append({
            "pattern": representative,
            "related_phrases": ordered_terms,
            "count": len(matched_documents),
            "percentage": round(
                len(matched_documents) / len(eligible_reviews) * 100,
                1,
            ),
            "examples": [
                {
                    "review_id": eligible_reviews[index]["review_id"],
                    "text": eligible_reviews[index]["text"],
                }
                for index in example_indices
            ],
            "_score": sum(term_scores[term] for term in terms),
        })

    phrase_patterns = [
        pattern for pattern in patterns
        if any(" " in phrase for phrase in pattern["related_phrases"])
    ]
    patterns = [
        pattern for pattern in patterns
        if not (
            len(pattern["pattern"].split()) == 1
            and any(
                pattern["pattern"] in phrase.split()
                and phrase_pattern["count"] >= pattern["count"] * 0.75
                for phrase_pattern in phrase_patterns
                for phrase in phrase_pattern["related_phrases"]
                if " " in phrase
            )
        )
    ]
    patterns.sort(
        key=lambda item: (
            -item["count"],
            -item["_score"],
            item["pattern"],
        )
    )
    result["patterns"] = [
        {key: value for key, value in pattern.items() if key != "_score"}
        for pattern in patterns[:top_n]
    ]
    return result
