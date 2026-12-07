# Classifier Research

## Problem

TiffinRocket reviews need one supported complaint theme and one sentiment so
operations can prioritize recurring negative problems. A weekly report counts
negative themes and gives an example for each. The classifier predicts one
theme, so it cannot represent every issue in a review.

## Dataset

The generated dataset contains 1,500 reviews from 2026-09-28 through
2026-10-25. Exactly 600 have both labels; the remaining 900 were left
unlabelled and were not used for training or evaluation.

| Label | Count |
| --- | ---: |
| `late_delivery` | 51 |
| `cold_food` | 82 |
| `wrong_item` | 74 |
| `rude_staff` | 53 |
| `price` | 55 |
| `app_issue` | 81 |
| `other` | 204 |
| **Themes total** | **600** |

| Sentiment | Count |
| --- | ---: |
| `negative` | 349 |
| `positive` | 129 |
| `neutral` | 122 |

The data generator notes that a small portion of labels may be incorrect.
Class imbalance is material: `other` is the largest theme, while
`late_delivery` is the smallest.

The ReviewPulse dashboard independently prepares its overview metrics from
the loaded CSV. For this dataset snapshot, the checks matched 1,500 total
reviews, 600 fully labelled reviews, 349 negative, 129 positive, 122 neutral,
and 7 observed theme labels. Total review volume includes unlabelled rows;
sentiment and theme metrics use only rows with valid original labels.

## Approaches and evaluation

Three variants were compared:

1. **Rules only.** Regex keyword patterns identify supported themes, using the
   first matched category. A small positive/negative word list determines
   sentiment; absent a signal, the prediction is `other` / `neutral`.
2. **TF-IDF + Logistic Regression.** Separate classifiers use word n-grams
   (1-2) and character n-grams (2-5), combined with `FeatureUnion`.
   Logistic Regression uses `class_weight="balanced"` and `random_state=42`.
3. **Selected hybrid.** Uses the same trained models, but applies the
   first-mentioned-theme rule only if patterns match at least two distinct
   supported themes. Sentiment remains the Logistic Regression prediction.
   The narrower exception preserves the stated first-complaint behavior
   without the broad overrides used in the initial implementation.

The evaluation used only the 600 labelled rows. A reproducible
`StratifiedGroupKFold` split (`n_splits=5`, shuffle enabled, seed 42) was
stratified by theme; one fold was held out (479 train / 121 test). Case-folded,
whitespace-normalized identical review texts were grouped so duplicates could
not cross the split. No duplicate text overlapped. Both vectorizers were fitted
only on the training partition. The same held-out rows were used for each
approach and both targets. The unlabelled rows were not used.

### Overall results

| Approach | Theme accuracy | Theme macro F1 | Sentiment accuracy | Sentiment macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Rules only | 0.6446 | 0.610 | 0.5537 | 0.552 |
| TF-IDF + Logistic Regression | 0.9008 | 0.887 | 0.8430 | 0.811 |
| Selected hybrid | 0.8926 | 0.873 | 0.8430 | 0.811 |

The held-out theme support was 16 `app_issue`, 17 `cold_food`,
10 `late_delivery`, 41 `other`, 11 `price`, 11 `rude_staff`, and 15
`wrong_item`. Sentiment support was 70 negative, 23 positive, and 28 neutral.

### Theme classification reports

Each cell is precision / recall / F1 (support). Reports use 3-decimal
rounding; the accuracy values above use the full underlying scores.

| Theme | Rules only | TF-IDF + Logistic Regression | Selected hybrid |
| --- | --- | --- | --- |
| `late_delivery` | .500 / .500 / .500 (10) | .800 / .800 / .800 (10) | .778 / .700 / .737 (10) |
| `cold_food` | .889 / .941 / .914 (17) | .895 / 1.000 / .944 (17) | .895 / 1.000 / .944 (17) |
| `wrong_item` | .636 / .467 / .538 (15) | 1.000 / .933 / .966 (15) | 1.000 / .933 / .966 (15) |
| `rude_staff` | .857 / .545 / .667 (11) | .917 / 1.000 / .957 (11) | .846 / 1.000 / .917 (11) |
| `price` | .600 / .273 / .375 (11) | .727 / .727 / .727 (11) | .727 / .727 / .727 (11) |
| `app_issue` | .692 / .562 / .621 (16) | .933 / .875 / .903 (16) | .933 / .875 / .903 (16) |
| `other` | .561 / .780 / .653 (41) | .925 / .902 / .914 (41) | .925 / .902 / .914 (41) |
| **Macro avg** | **.677 / .581 / .610** | **.885 / .891 / .887** | **.872 / .877 / .873** |
| **Weighted avg** | **.659 / .645 / .635** | **.902 / .901 / .901** | **.894 / .893 / .892** |

### Sentiment classification reports

The sentiment predictions are the same for the TF-IDF and selected hybrid
approaches.

| Sentiment | Rules only | TF-IDF + Logistic Regression / selected hybrid |
| --- | --- | --- |
| `positive` | .652 / .652 / .652 (23) | .826 / .826 / .826 (23) |
| `negative` | .691 / .543 / .608 (70) | .913 / .900 / .906 (70) |
| `neutral` | .326 / .500 / .394 (28) | .690 / .714 / .702 (28) |
| **Macro avg** | **.556 / .565 / .552** | **.810 / .813 / .811** |
| **Weighted avg** | **.599 / .554 / .567** | **.845 / .843 / .844** |

## Findings and choice

Rules alone are quick and explainable, but miss varied wording and context;
their held-out accuracy was substantially lower. Logistic Regression with
word and character features performed best overall. Character n-grams help
with some spelling variation, but do not solve every typo or informal phrase.
Broadly applying rule overrides lowered both measured accuracies (to 0.8099
theme and 0.7438 sentiment), so those overrides were removed.

The selected narrow hybrid gives up 0.8 percentage points of theme accuracy
versus the unmodified model on this split, while explicitly honoring
first-mentioned priority when two or more supported categories are detected.
It retains the model's sentiment performance. This is a deliberate,
measured trade-off for the required multi-complaint behavior, not evidence that
the hybrid is universally more accurate.

Held-out errors show the remaining limits. Mild wording such as “fees are
slightly high” was labelled negative but predicted neutral; short positive
texts such as “TASTY” were sometimes predicted neutral. Mixed concerns and
misspellings also caused theme confusion, for example an OTP problem next to
a price reference and a misspelled “mixup” review. Some generated labels may
also be noisy or borderline, so a single mismatch is not always proof that
the prediction is semantically wrong. Hinglish and sarcasm are represented in
the dataset, but only 121 reviews were held out and performance on other
writing styles is unknown.

## Limitations and future work

- One small, synthetic holdout is not a guarantee of performance on live
  customer feedback. A larger, manually reviewed test set is needed.
- The label distribution is imbalanced, and the source warns of label noise.
- Single-label classification cannot capture every complaint in a message.
- Rules and word/character n-grams can still miss sarcasm, subtle sentiment,
  spelling variation, and Hinglish expressions.
- Future work should audit mislabeled and ambiguous examples, collect more
  examples for underrepresented themes, compare repeated stratified
  cross-validation, and evaluate multi-label output before expanding scope.

## Top complaint priorities

The additional `top_complaint_priorities()` function uses the project's
existing theme and sentiment labels; it does not train a new model or change
the evaluation results above. It counts negative reviews by theme, ranks
themes by count (alphabetically breaking ties), and returns up to three
priorities with a share, a representative review, and a theme-specific
suggested action. Missing or invalid labels are filled with the existing
classifier. As in `weekly_report()`, `other` is not a ranked complaint
priority.

When `week_start` is supplied, counts and percentage shares cover that
seven-day period. The percentage denominator includes all negative reviews in
the period, including `other`, so priority shares need not total 100%.
Optional trends compare each returned theme's current count with the
preceding seven-day window. They are reported only when both windows contain
at least one dated review on every calendar day; otherwise the trend is
unavailable (`None`). Without a start date, priorities cover all supplied
reviews and no trend is inferred. This daily-date check is a conservative
coverage guard, not proof that the input contains every review.

## Complaint Root-Cause Explorer

`explore_complaint_patterns(reviews, theme, top_n=5)` is a separate
descriptive feature. It selects only supported theme labels matching the
requested theme, negative sentiment labels, and non-empty text. It does not
infer missing labels. With the generated data, only the 600 fully labelled
rows can be considered; the unlabelled rows and rows for other themes or
sentiments are reported as excluded.

Rows with matching text after Unicode NFKC normalization, case-folding, and
whitespace normalization are treated as duplicate review text. The first is
kept; further copies are counted as duplicates and excluded from support
statistics. The result gives total input, eligible unique, duplicate, and
excluded counts, which reconcile to the number of input rows. Examples retain
their original text and `review_id` (or `None` when an ID is absent).

For eligible reviews, the feature splits text into sentence-like segments and
uses scikit-learn TF-IDF word n-grams (1–3 words). English and explicit
domain-generic terms are filtered. A phrase needs one supporting review when
fewer than five unique reviews are eligible; otherwise its minimum support is
`max(2, ceil(5% of eligible reviews))`. At most the 100 most-supported
candidate terms are grouped. Multiword terms are linked deterministically
when their token-set Jaccard similarity is at least 0.5; singleton terms are
kept separate. A redundant single-word pattern is suppressed when a
containing multiword pattern has at least 75% of its support. The top patterns
are ranked by support, TF-IDF score, then phrase text.

Each pattern's support counts distinct eligible reviews containing any of
its grouped phrases; percentages use all eligible unique reviews for that
theme as the denominator. A review can contain phrases from different
patterns, so pattern counts overlap and pattern percentages can sum to more
than 100%. These are repeated wording patterns, not evidence that a specific
operational cause has been established.

This feature does not fit or change the supervised theme/sentiment
classifiers, alter the earlier 479/121 evaluation split, or measure
classification performance. TF-IDF is used only to describe wording in the
eligible review subset supplied to the function; no accuracy improvement is
claimed. Limitations include the small number of labelled examples per theme,
the hand-maintained generic-term list, English-focused tokenization, possible
label noise, and the fact that stopword filtering or phrase grouping can hide
or combine useful details. Human review is needed before turning a pattern
into an operational explanation or action.

## ReviewPulse dashboard

ReviewPulse is a Streamlit user interface with Plotly visualizations and
Pandas-based data preparation. It adds Overview, Complaint Priorities, Pattern
Explorer, Sentiment Analysis, Weekly Trends, and Review Explorer views. The
sidebar supplies theme, sentiment, and date filters; Review Explorer also
supports text search.

Dashboard calculations preserve label provenance:

- Total volume and daily review counts use all dataset rows with valid dates.
- Sentiment and theme distributions use only rows with supported original
  theme and sentiment labels.
- The optional Review Explorer prediction mode calls the existing
  `classify()` function for incomplete rows and labels the results as model
  predictions. Those predictions are excluded from original-label metrics
  and are not treated as held-out evaluation.
- Complaint priorities, weekly summaries, and phrase patterns delegate to
  `top_complaint_priorities()`, `weekly_report()`, and
  `explore_complaint_patterns()`. The dashboard does not duplicate their
  ranking, trend, or phrase-grouping logic.
- Trends remain unavailable when the existing date-coverage requirements are
  not met. Pattern groups remain descriptive and may overlap; they do not
  establish operational causes.

The dashboard does not change model training, classifier APIs, the dataset,
or the 479/121 holdout results reported above. Dashboard tests cover data
preparation, original-versus-predicted provenance, inclusive date filters,
daily volume, and integration with the report APIs. In the implementation
smoke check, all six views and the optional prediction mode rendered without
Streamlit exceptions; the full test suite passed 38 tests. This is a
functional integration check, not a new model-performance evaluation.
