# triage-audit

Pandas/scikit-learn label-validity checks for medical triage datasets. Each check is a pure function in
`src/triage_audit/checks.py` returning `Result(name, status, metrics, threshold)` with status `pass|warn|fail`.

## Checks

| check | asks | fail / warn threshold (heuristic) |
|---|---|---|
| `label_alias(df, a, b)` | are two label columns identical or one-to-one? | fail: identical or bijection; warn: one-way deterministic |
| `text_label_dependence(df, label, features=|text=)` | 5-fold CV logistic regression (one-hot or TF-IDF), seed 0, vs majority baseline | fail: gain < 0.02; warn: < 0.05 |
| `template_collapse(df, features, label)` | distinct feature combinations / rows; is label a function of them? | fail: ratio < 0.01; warn: < 0.1 |
| `language_label_check(df, text, language, expected_script)` | Unicode script of text vs script expected for declared language (Latin, Devanagari, Gurmukhi, Gujarati; other scripts count as mismatch) | fail: mismatch rate > 0.10; warn: > 0.01 |
| `split_overlap(train, test, features, label)` | test rows whose feature key is in train, exact (features+label) duplicates, label agreement on overlaps | fail: overlap > 0.20; warn: > 0.05 or agreement < 0.9 |
| `class_balance(df, label)` | majority and rarest class share | fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01 |

`run_all(df, config, test=None)` runs the checks whose config keys are present; `write_markdown` / `write_json` write reports.

## Run

```
python -m pytest -q                                  # 9 passed
python -I -X utf8 scripts/real_runs.py hf            # also: ddxplus, meditriage
```

Tests use small synthetic frames with known answers (identical columns fail `label_alias`; random labels give
a CV gain below 0.05; etc.).

## Results

Each row comes from `results/<name>.md` / `.json`, which record the exact command. Input files were only read.

| dataset | check | value | status |
|---|---|---|---|
| multilingual_medical_symptom_triage (13,923 rows) | label_alias severity vs urgency | bijection | FAIL |
| | text_label_dependence, 3 symptom columns, severity | CV acc 0.3789 vs majority 0.3667 | FAIL |
| | same, in-sample majority-severity per symptom triple (not CV) | 0.3853 | info |
| | text_label_dependence, patient_query TF-IDF | 0.3776 vs 0.3667 | FAIL |
| | template_collapse | 10 distinct triples; each maps to one disease, not to one severity | FAIL |
| | language_label_check | 4,252 of 13,923 mismatches (30.5%) | FAIL |
| DDXPlus (1,025,602 train / 134,529 test) | split_overlap on evidence set | 19.57% of test sets in train, label agreement 0.9999 | WARN |
| | train duplicate evidence sets | 20.1% | |
| | class_balance (49 pathologies) | majority 6.3%, rarest 0.03% | WARN |
| MediTriageAI dataset.csv (19,996 rows) | class_balance severity_heuristic | S4 94.2% | FAIL |
| | English texts repeating an earlier text | 2,641 of 4,999 | warn |
| | split_overlap on text, train vs test | 26.75% overlap, label agreement 1.0 | FAIL |
| | split_overlap on seed_id, train vs test | 0.0% | PASS |
| | text_label_dependence, TF-IDF | 0.9627 vs majority 0.9415 | WARN |

Reproduction notes:
- Earlier manual 0.385 vs 0.367 is reproduced only as the in-sample per-triple lookup (0.3853). Cross-validated, the gain is 0.012; the conclusion (not predictable) is unchanged.
- HF language column: detected scripts include Gujarati (1,269 rows) and "none" (1,257 rows; a sample row I inspected was Telugu), so the 3-value language column does not describe the text.
- DDXPlus overlap 0.1957 and label agreement 0.9999 match the earlier 19.6% / 99.99%; train duplicates 0.201 matches 20.1%.
- DDXPlus label for the overlap check is PATHOLOGY; severity (from `release_conditions.json`) was mapped for all rows and only its class balance is reported.

## Limits

- It cannot prove clinical validity; it detects structural problems (aliasing, leakage, collapse, unpredictable labels), not whether a label is medically right.
- Thresholds are heuristics chosen here, not validated standards.
- Dependence uses a linear model on a 50,000-row cap (seeded); a low gain may reflect model limits as well as label noise.
- Script detection reflects Unicode ranges only; romanised Hinglish and English are both "Latin", and the mapping from declared language to script is supplied by the user.
- Overlap uses exact string keys, so near-duplicates are not caught.
