# AZ4C Campus Challenge — Customer Complaints

A Python project and interactive dashboard that classify food-delivery reviews
by complaint theme and sentiment, then summarize negative themes over a
seven-day reporting period.

## Problem

Customer reviews contain recurring issues such as late deliveries, cold food,
and payment problems. This project turns each review into one theme and one
sentiment label so a team can prioritize problems without reading every review
individually.

## Features

- Classifies one or more review texts with a TF-IDF and Logistic Regression
  model trained from the labelled dataset.
- Uses a limited first-mentioned rule when a review clearly mentions multiple
  supported complaint themes.
- Returns only supported theme and sentiment labels.
- Produces a report of up to three negative themes for a seven-day period,
  with counts and one example per theme.
- Ranks top customer complaint priorities with percentage shares, suggested
  actions, and optional week-over-week trends.
- Explores recurring wording in labelled negative reviews for a selected theme
  using TF-IDF, phrase grouping, and original review evidence.
- Includes ReviewPulse, an interactive dashboard for dataset metrics, weekly
  complaint priorities, sentiment trends, text patterns, and review search.
- Includes tests for classification behavior and weekly report edge cases.

## Labels

**Themes:** `late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`,
`app_issue`, and `other`.

**Sentiments:** `positive`, `negative`, and `neutral`.

`other` covers praise, neutral reviews, and complaints outside the supported
categories.

## Project structure

```text
data/
  generate.py        # creates the challenge dataset
  reviews.csv        # generated locally; ignored by Git
  customer_reviews.csv # dashboard submissions; generated locally and ignored
reviews/
  __init__.py        # public exports
  classifier.py      # classification, reports, priorities, phrase exploration
  llm.py             # optional OpenAI-compatible helper; not used by classifier
app.py               # ReviewPulse Streamlit application
dashboard_data.py    # dashboard data preparation and filtering
tests/
  test_sample.py     # challenge-provided tests
  test_own.py        # project edge-case tests
  test_dashboard.py  # dashboard data and report integration tests
inspect_data.py      # optional dataset inspection
RESEARCH.md           # methodology, measured results, and limitations
DEMO_SCRIPT.md        # five-minute screen sequence and submission checklist
requirements.txt
```

## Requirements and installation

Python 3.10 or newer is required. The generated `data/reviews.csv` is
personalized by the challenge and is intentionally not tracked. Generate it
locally with the email associated with your challenge invitation.

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python data\generate.py --me YOUR_INVITATION_EMAIL
```

### macOS, Linux, or another Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python data/generate.py --me YOUR_INVITATION_EMAIL
```

Replace `YOUR_INVITATION_EMAIL` with your own challenge invitation email; do
not commit or publish it.

## ReviewPulse dashboard

ReviewPulse is a Streamlit dashboard using Plotly charts and the existing
scikit-learn classifier. Its sidebar navigation provides six views:

**Technology stack:** Python, Streamlit, Plotly, pandas, and scikit-learn.

| View | What it shows |
| --- | --- |
| Overview | Dataset totals and interactive sentiment, theme, theme-versus-sentiment, and review-volume charts |
| Complaint Priorities | Top negative themes, shares, representative reviews, suggested actions, and available trends |
| Pattern Explorer | Repeated phrases and original review evidence for a selected negative theme |
| Sentiment Analysis | Sentiment distribution, sentiment by theme, and sentiment over time |
| Weekly Trends | Weekly review volume, labelled sentiment, the existing weekly report, and eligible trend/pattern details |
| Review Explorer | Add and classify sample reviews; search/filter review records by text, theme, sentiment, and date |

All dashboard figures are calculated from local CSV data. Total review volume
includes the generated dataset and saved dashboard submissions; sentiment and
theme summaries use rows with original, supported labels. The priorities,
weekly report, and pattern views call the existing
`top_complaint_priorities()`, `weekly_report()`, and
`explore_complaint_patterns()` functions rather than reproducing their
business logic.

Review Explorer offers an explicit opt-in to classify rows with incomplete
labels. It identifies those values as model predictions. Predictions do not
replace original labels, enter dashboard summary metrics, change the source
CSV, or represent new evaluation results. Weekly trends are shown only when
the existing report logic considers date coverage sufficient; otherwise they
are marked unavailable.

To try a review in the dashboard, open **Review Explorer**, enter the text in
**Add a customer review**, and select **Classify and save review**. ReviewPulse
shows the predicted theme and sentiment, then stores the review in
`data/customer_reviews.csv`. This separate local file is loaded into the
Review Explorer on subsequent reruns and is ignored by Git. The generated
`data/reviews.csv` remains unchanged. Dashboard-added predictions are visibly
marked as model predictions and are not included in original-label evaluation
metrics.

For the generated dataset used during implementation, before any dashboard
submissions, the dashboard data checks matched 1,500 reviews, 600 originally
labelled reviews (349 negative, 129 positive, and 122 neutral), and all 7
observed theme labels. These figures are calculated from local CSV data at
runtime; regenerated data or saved sample reviews can change total review
volume.

### Launch

From the project root, after installing requirements and generating the data:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

**macOS, Linux, or another Python environment**

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

Streamlit prints the local URL (normally `http://localhost:8501`) in the
terminal.

### Screenshots

Screenshots are not included yet. Add verified captures under `screenshots/`
when preparing the submission, then link them here.

## Use the classifier

Run Python from the project root after installing dependencies and generating
the dataset:

```python
from reviews import classify

classify([
    "Great, only 90 minutes late",
    "The app crashed during payment",
])
```

Example result:

```python
[
    {"theme": "late_delivery", "sentiment": "negative"},
    {"theme": "app_issue", "sentiment": "negative"},
]
```

## Generate a weekly report

`week_start` is an ISO date string; the report includes that date and the next
six days.

```python
from reviews import load_reviews, weekly_report

reviews = load_reviews()
weekly_report(reviews, "2026-09-28")
```

The report contains at most three themes, ordered by count descending and
alphabetically for ties. Positive reviews and `other` are excluded. Existing
theme and sentiment labels are used when both are present; otherwise the
review is classified.

## Top 3 complaint priorities

Use the separate priorities function when you need percentage shares,
recommended actions, or trends. The existing `weekly_report()` output remains
unchanged.

```python
from reviews import load_reviews, top_complaint_priorities

reviews = load_reviews()
priorities = top_complaint_priorities(reviews, "2026-10-05")
for item in priorities:
    print(item)
```

Each item includes `theme`, `count`, `percentage`, `example`, `action`, and
`trend`. Counts are ranked descending, with theme names alphabetically
breaking ties. `other` is not ranked as a complaint priority, but negative
`other` reviews are included in the percentage denominator; therefore, the
displayed shares may sum to less than 100%. The result contains fewer than
three items when fewer themes have negative reviews and is empty when there
are no eligible reviews. Missing or invalid labels are filled using the
existing classifier.

Pass `week_start` to scope counts and shares to that date and the next six
days. Trend values compare negative theme counts with the previous seven-day
window. A trend is returned only when both windows have at least one dated
review on every calendar day; otherwise `trend` is `None`. When `week_start`
is omitted, priorities cover all supplied reviews and trends are unavailable.

## Complaint Root-Cause Explorer

The explorer surfaces recurring **text patterns**, not confirmed operational
causes. It uses only rows with a supported theme matching the selected theme,
`negative` sentiment, and non-empty text. Missing or invalid labels are
excluded rather than inferred, so the 900 unlabelled rows in the generated
dataset do not enter the analysis.

```python
from reviews import explore_complaint_patterns, load_reviews

result = explore_complaint_patterns(load_reviews(), "app_issue")
print(result["eligible_review_count"], result["duplicate_review_count"])
for pattern in result["patterns"]:
    print(pattern["pattern"], pattern["count"], pattern["percentage"])
    for example in pattern["examples"]:
        print(example["review_id"], example["text"])
```

The result reports `total_review_count`, `eligible_review_count`,
`duplicate_review_count`, `excluded_review_count`, `min_pattern_support`, and
the patterns. Counts reconcile as total = eligible + duplicates + excluded.
Eligible reviews are distinct usable reviews after exact normalized-text
deduplication (Unicode normalization, case-folding, and whitespace
normalization); duplicate rows do not inflate pattern support. Excluded rows
include other themes/sentiments, missing or invalid labels, missing text, and
non-dictionary inputs.

TF-IDF word n-grams (1–3 words) rank phrases after English and explicit
domain-generic stopword filtering. Very small themes may return a pattern
supported by one review; otherwise, the minimum support is at least two
reviews and about 5% of eligible reviews. Similar multiword phrases are
grouped deterministically by token overlap. Each pattern includes the number
and percentage of distinct eligible reviews that contain any grouped phrase,
plus up to three original examples with their `review_id` and text. Missing
IDs are represented as `None`.

Pattern groups can overlap: a review may contain phrases from more than one
group. Therefore, pattern counts are not mutually exclusive and their
percentages can sum to more than 100%. TF-IDF is used only for this descriptive
analysis; the classifier is not retrained, no held-out performance claim is
made, and text co-occurrence does not establish a real-world root cause.

## Tests

From the project root, run:

```bash
pytest -v
```

## Evaluation

On a reproducible, duplicate-grouped holdout of 121 labelled reviews (479 used
for training), the selected approach reached **89.3% theme accuracy** and
**84.3% sentiment accuracy**. The split used seed 42, stratified by theme; the
vectorizers were fitted only on its training partition. See
[RESEARCH.md](RESEARCH.md) for per-class reports, comparisons, and limitations.

## Limitations

The dataset is small and synthetic, with imbalanced classes and some
potentially noisy labels. Short, ambiguous, sarcastic, misspelled, and
Hinglish reviews can still be misclassified. Each review receives one theme,
so simultaneous problems are not fully represented. A single held-out split
does not establish performance on live customer feedback.

## AI tools disclosure

AI assistance was used in this project session to inspect the existing
implementation, evaluate model variants, refine code and tests, and draft
this documentation. The reported metrics were computed locally against the
provided labelled data; no hosted AI model was used to generate classifier
predictions. Review and verify the code and results before submitting.
