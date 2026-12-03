# Graph (node tree; edges in notes: reads, produces, evaluated_by)

- data: hf_csv  (MediTriageAI_data/raw_hf/multilingual_medical_symptom_triage.csv, read-only)
- data: ddxplus  (MediTriageAI_data/ddxplus zips + release_conditions.json, read-only)
- data: meditriage_csv  (MediTriageAI/meditriage/data/processed/dataset.csv, read-only)
- check: src/triage_audit/checks.py
  - check: label_alias
  - check: text_label_dependence
  - check: template_collapse
  - check: language_label_check
  - check: split_overlap
  - check: class_balance
- check: src/triage_audit/report.py  (run_all, write_markdown, write_json; reads all checks above)
- check: tests/test_checks.py  (synthetic frames; evaluates every check above)
- check: scripts/real_runs.py  (reads hf_csv | ddxplus | meditriage_csv; calls report.py; produces results below)
  - result: results/hf.md, results/hf.json  (reads hf_csv)
  - result: results/ddxplus.md, results/ddxplus.json  (reads ddxplus)
  - result: results/meditriage.md, results/meditriage.json  (reads meditriage_csv)
- doc: README.md  (every number cites a result node above or the pytest run)
- doc: docs/GRAPH.md
