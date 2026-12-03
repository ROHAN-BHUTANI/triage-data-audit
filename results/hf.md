# multilingual_medical_symptom_triage (HF)

Command: `python -I -X utf8 scripts/real_runs.py hf`

| check | status | threshold |
|---|---|---|
| label_alias | FAIL | fail: identical or bijection; warn: one-way deterministic |
| text_label_dependence | FAIL | fail: gain < 0.02; warn: gain < 0.05 |
| template_collapse | FAIL | fail: distinct/rows < 0.01; warn: < 0.1 |
| language_label_check | FAIL | fail: mismatch rate > 0.10; warn: > 0.01 |
| class_balance | PASS | fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01 |
| template_collapse[label=disease] | FAIL | fail: distinct/rows < 0.01; warn: < 0.1 |
| in_sample_triple_lookup | INFO | not cross-validated; reproduces the earlier manual 0.385 |
| text_label_dependence[patient_query] | FAIL | fail: gain < 0.02; warn: gain < 0.05 |

## label_alias: FAIL

- identical: False
- bijection: True
- a_determines_b: True
- b_determines_a: True

## text_label_dependence: FAIL

- cv_accuracy: 0.3789
- majority_baseline: 0.3667
- gain: 0.0122
- rows_used: 13923

## template_collapse: FAIL

- rows: 13923
- distinct_combinations: 10
- ratio: 0.000718
- label_deterministic: False

## language_label_check: FAIL

- rows_checked: 13923
- mismatches: 4252
- mismatch_rate: 0.3054
- per_language: {'English': {'mismatches': 1610, 'rows': 4570}, 'Hindi': {'mismatches': 836, 'rows': 4532}, 'Hinglish': {'mismatches': 1806, 'rows': 4821}}
- detected_script_counts: {'Latin': 6008, 'Devanagari': 5389, 'Gujarati': 1269, 'none': 1257}

## class_balance: PASS

- classes: 3
- majority_class: Mild
- majority_share: 0.3667
- rarest_class: Severe
- rarest_share: 0.2683

## template_collapse[label=disease]: FAIL

- rows: 13923
- distinct_combinations: 10
- ratio: 0.000718
- label_deterministic: True

## in_sample_triple_lookup: INFO

- majority_severity_per_triple_accuracy: 0.3853

## text_label_dependence[patient_query]: FAIL

- cv_accuracy: 0.3776
- majority_baseline: 0.3667
- gain: 0.0109
- rows_used: 13923
