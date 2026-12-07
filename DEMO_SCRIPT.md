# Five-Minute Demo Script

## Screen sequence and narration

### 0:00–0:30 — Introduce the problem

**Show:** Project title and the repository root.

**Say:** “This project classifies TiffinRocket customer reviews by complaint
theme and sentiment, then summarizes the most frequent negative problems in a
week. The goal is to help an operations team prioritize recurring issues.”

### 0:30–1:10 — Show the project and labels

**Show:** `reviews/classifier.py`, `reviews/__init__.py`, and the supported
label list in `README.md`. Point out that `data/reviews.csv` is generated
locally and ignored by Git.

**Say:** “The classifier returns one supported theme and sentiment per review.
The model uses word and character TF-IDF features with Logistic Regression.
When multiple supported complaint types are clearly mentioned, a narrow rule
selects the first-mentioned type.”

### 1:10–1:50 — Run sample classifications

**Show:** A Python terminal from the project root.

```python
from reviews import classify
classify(["Great, only 90 minutes late", "The app crashed during payment"])
```

**Say:** “The sarcasm example is still negative and tagged as late delivery;
the payment failure is an app issue. Predictions use only the documented
theme and sentiment labels.”

### 1:50–2:30 — Generate the weekly report

**Show:** The same Python terminal.

```python
from pprint import pprint
from reviews import load_reviews, weekly_report

rows = load_reviews()
pprint(weekly_report(rows, rows[0]["date"]))
```

**Say:** “The report covers the selected date and the next six days. It counts
negative themes only, excludes `other`, and returns up to three themes with an
example review.”

### 2:30–3:10 — Run the tests

**Show:** Run `pytest -v` from the project root and show the passing summary.

**Say:** “The tests cover empty and single-item inputs, typos and Hinglish,
sentiment and sarcasm, first-complaint priority, weekly boundaries and
exclusions, tie-breaking, example selection, and labeled versus unlabelled
reviews.”

### 3:10–4:20 — Explain the research

**Show:** `RESEARCH.md`, especially the methodology and results tables.

**Say:** “I used only the 600 labelled reviews and held out 121 with a
reproducible, theme-stratified split. Identical normalized texts could not
cross the split, and vectorizers were fitted only on training examples.
Rules alone reached 64.5% theme and 55.4% sentiment accuracy. TF-IDF with
Logistic Regression reached 90.1% and 84.3%. The selected hybrid reached
89.3% theme and 84.3% sentiment accuracy. I kept its narrow first-complaint
rule because that behavior is required, while broad overrides hurt measured
accuracy.”

### 4:20–5:00 — Limitations and close

**Show:** The limitations and AI disclosure in `README.md`.

**Say:** “The dataset is small, synthetic, imbalanced, and may contain noisy
labels. More manually reviewed examples would be needed before relying on
these scores for live customer support. AI assistance was used for code,
evaluation, tests, and documentation; the scores shown were computed locally.
Thank you.”

## Final submission checklist

- [ ] Regenerate `data/reviews.csv` with the challenge invitation email.
- [ ] Run `pytest -v` and confirm all tests pass.
- [ ] Review the final README, research results, and AI disclosure.
- [ ] Confirm the public repository contains no virtual environment, cache,
      generated review CSV, credentials, or personal invitation email.
- [ ] Confirm the default branch is `main`; review the staged files before
      committing.
- [ ] Record and review a video no longer than five minutes.
- [ ] Upload the video with the required visibility and access settings.
- [ ] Send both repository and video links through the challenge submission
      process before its deadline.

The script is preparation only; no video has been recorded or uploaded.
