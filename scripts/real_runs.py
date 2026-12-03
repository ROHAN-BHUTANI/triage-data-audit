"""Real-data runs. Usage: python -I -X utf8 scripts/real_runs.py {hf|ddxplus|meditriage}
Inputs are read-only; files are parsed as data (csv/json/ast.literal_eval) and never executed."""
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage_audit import checks, run_all, write_json, write_markdown  # noqa: E402

DATA = Path(r"C:\Users\bhuta\Desktop\MediTriageAI_data")
CMD = "python -I -X utf8 scripts/real_runs.py " + " ".join(sys.argv[1:])
OUT = ROOT / "results"


def hf():
    cols = "patient_query language disease category severity urgency symptom_1 symptom_2 symptom_3 age".split()
    df = pd.read_csv(DATA / "raw_hf" / "multilingual_medical_symptom_triage.csv", usecols=cols)
    sym = ["symptom_1", "symptom_2", "symptom_3"]
    res = run_all(df, {"label": "severity", "alias_label": "urgency", "features": sym,
                       "text": "patient_query", "language": "language",
                       "expected_script": {"English": "Latin", "Hindi": "Devanagari", "Hinglish": "Latin"}})
    # extra: disease as label for the same symptom triples, and text-only dependence
    r = checks.template_collapse(df, sym, "disease")
    r.name = "template_collapse[label=disease]"
    res.append(r)
    lookup = df.groupby(sym).severity.agg(lambda s: s.value_counts().iloc[0]).sum() / len(df)
    res.append(checks.Result("in_sample_triple_lookup", "info",
                             {"majority_severity_per_triple_accuracy": round(float(lookup), 4)},
                             "not cross-validated; reproduces the earlier manual 0.385"))
    r = checks.text_label_dependence(df, "severity", text="patient_query")
    r.name = "text_label_dependence[patient_query]"
    res.append(r)
    return "multilingual_medical_symptom_triage (HF)", "hf", res


def ddxplus():
    cond = json.loads((DATA / "ddxplus" / "release_conditions.json").read_text(encoding="utf-8"))
    sev = {v["cond-name-eng"]: v["severity"] for v in cond.values()}

    def load(name):
        with zipfile.ZipFile(DATA / "ddxplus" / f"release_{name}_patients.zip") as z:
            d = pd.read_csv(z.open(z.namelist()[0]), usecols=["PATHOLOGY", "EVIDENCES"])
        # EVIDENCES looks like "['E_55', 'E_57_@_V_10']"; plain string parsing is much faster than literal_eval
        d["ev_key"] = d["EVIDENCES"].map(lambda s: ",".join(sorted(s.strip("[]").replace("'", "").split(", "))))
        d["severity"] = d["PATHOLOGY"].map(sev)
        return d.drop(columns="EVIDENCES")

    train, test = load("train"), load("test")
    res = run_all(train, {"label": "PATHOLOGY", "overlap_features": ["ev_key"]}, test=test)
    res.insert(0, checks.template_collapse(train, ["ev_key"], "PATHOLOGY"))
    r = checks.class_balance(train, "severity")
    r.name = "class_balance[severity]"
    r.metrics["unmapped_severity_rows"] = int(train["severity"].isna().sum())
    res.append(r)
    return "DDXPlus (label=PATHOLOGY, features=evidence set)", "ddxplus", res


def meditriage():
    df = pd.read_csv(r"C:\Users\bhuta\Desktop\MediTriageAI\meditriage\data\processed\dataset.csv",
                     usecols=["language", "text", "severity_heuristic", "seed_id", "split"])
    train, test = df[df.split == "train"], df[df.split == "test"]
    res = run_all(train, {"label": "severity_heuristic", "dependence_text": "text", "text": "text",
                          "language": "language", "expected_script": {"en": "Latin", "hinglish": "Latin"},
                          "overlap_features": ["text"]}, test=test)
    r = checks.split_overlap(train, test, ["seed_id"], "severity_heuristic")
    r.name = "split_overlap[seed_id]"
    res.append(r)
    r = checks.class_balance(df, "severity_heuristic")
    r.name = "class_balance[all splits]"
    res.append(r)
    en = df[df.language == "en"]["text"]
    res.append(checks.Result("english_duplicate_texts", "warn" if en.duplicated().any() else "pass",
                             {"en_rows": len(en), "repeat_rows": int(en.duplicated().sum()),
                              "distinct_texts_repeated": int(en[en.duplicated(keep=False)].nunique())},
                             "script-level count, no threshold"))
    return "MediTriageAI processed dataset.csv", "meditriage", res


if __name__ == "__main__":
    title, stem, results = {"hf": hf, "ddxplus": ddxplus, "meditriage": meditriage}[sys.argv[1]]()
    write_markdown(results, OUT / f"{stem}.md", title, CMD)
    write_json(results, OUT / f"{stem}.json", CMD)
    for r in results:
        print(r.name, r.status, r.metrics)
