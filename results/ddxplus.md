# DDXPlus (label=PATHOLOGY, features=evidence set)

Command: `python -I -X utf8 scripts/real_runs.py ddxplus`

| check | status | threshold |
|---|---|---|
| template_collapse | PASS | fail: distinct/rows < 0.01; warn: < 0.1 |
| split_overlap | WARN | fail: overlap > 0.20; warn: overlap > 0.05 or label agreement < 0.9 |
| class_balance | WARN | fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01 |
| class_balance[severity] | PASS | fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01 |

## template_collapse: PASS

- rows: 1025602
- distinct_combinations: 819500
- ratio: 0.799043
- label_deterministic: False

## split_overlap: WARN

- train_rows: 1025602
- test_rows: 134529
- feature_overlap_rate: 0.1957
- exact_duplicate_rate: 0.1957
- label_agreement: 0.9999
- train_duplicate_rate: 0.201

## class_balance: WARN

- classes: 49
- majority_class: URTI
- majority_share: 0.0628
- rarest_class: Bronchiolitis
- rarest_share: 0.0003

## class_balance[severity]: PASS

- classes: 5
- majority_class: 4
- majority_share: 0.3104
- rarest_class: 1
- rarest_share: 0.0777
- unmapped_severity_rows: 0
