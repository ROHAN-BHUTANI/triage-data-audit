# MediTriageAI processed dataset.csv

Command: `python -I -X utf8 scripts/real_runs.py meditriage`

| check | status | threshold |
|---|---|---|
| text_label_dependence | WARN | fail: gain < 0.02; warn: gain < 0.05 |
| language_label_check | PASS | fail: mismatch rate > 0.10; warn: > 0.01 |
| split_overlap | FAIL | fail: overlap > 0.20; warn: overlap > 0.05 or label agreement < 0.9 |
| class_balance | FAIL | fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01 |
| split_overlap[seed_id] | PASS | fail: overlap > 0.20; warn: overlap > 0.05 or label agreement < 0.9 |
| class_balance[all splits] | FAIL | fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01 |
| english_duplicate_texts | WARN | script-level count, no threshold |

## text_label_dependence: WARN

- cv_accuracy: 0.9627
- majority_baseline: 0.9415
- gain: 0.0212
- rows_used: 15996

## language_label_check: PASS

- rows_checked: 15996
- mismatches: 26
- mismatch_rate: 0.0016
- per_language: {'en': {'mismatches': 26, 'rows': 3999}, 'hinglish': {'mismatches': 0, 'rows': 11997}}
- detected_script_counts: {'Latin': 15970, 'none': 26}

## split_overlap: FAIL

- train_rows: 15996
- test_rows: 2000
- feature_overlap_rate: 0.2675
- exact_duplicate_rate: 0.2675
- label_agreement: 1.0
- train_duplicate_rate: 0.158

## class_balance: FAIL

- classes: 5
- majority_class: S4
- majority_share: 0.9415
- rarest_class: S1
- rarest_share: 0.0033

## split_overlap[seed_id]: PASS

- train_rows: 15996
- test_rows: 2000
- feature_overlap_rate: 0.0
- exact_duplicate_rate: 0.0
- label_agreement: None
- train_duplicate_rate: 0.75

## class_balance[all splits]: FAIL

- classes: 5
- majority_class: S4
- majority_share: 0.9418
- rarest_class: S1
- rarest_share: 0.0031

## english_duplicate_texts: WARN

- en_rows: 4999
- repeat_rows: 2641
- distinct_texts_repeated: 2150
