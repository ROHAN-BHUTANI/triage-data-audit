"""Label-validity checks. Each is a pure function returning a Result.

Thresholds are heuristics, stated in each docstring and in Result.threshold.
"""
from dataclasses import dataclass, field

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass
class Result:
    name: str
    status: str  # "pass" | "warn" | "fail"
    metrics: dict = field(default_factory=dict)
    threshold: str = ""


def _key(df, cols):
    """One hashable key per row from the given columns."""
    parts = [df[c].fillna("").astype(str) for c in cols]
    key = parts[0]
    for p in parts[1:]:
        key = key + "\x1f" + p
    return key


def label_alias(df, a, b):
    """Fail if columns a and b are identical or a one-to-one mapping (b adds no information).
    Warn if one determines the other but not vice versa. Else pass."""
    a_to_b = bool((df.groupby(a)[b].nunique() == 1).all())
    b_to_a = bool((df.groupby(b)[a].nunique() == 1).all())
    identical = bool((df[a].astype(str) == df[b].astype(str)).all())
    status = "fail" if identical or (a_to_b and b_to_a) else "warn" if a_to_b or b_to_a else "pass"
    return Result("label_alias", status,
                  {"identical": identical, "bijection": a_to_b and b_to_a,
                   "a_determines_b": a_to_b, "b_determines_a": b_to_a},
                  "fail: identical or bijection; warn: one-way deterministic")


def text_label_dependence(df, label, features=None, text=None, seed=0, folds=5, max_rows=50000):
    """5-fold CV accuracy of logistic regression (one-hot of `features`, or TF-IDF of `text`)
    vs a majority-class baseline in the same folds. Rows are subsampled to max_rows (seeded).
    gain = acc - baseline. fail: gain < 0.02 (label not predictable); warn: gain < 0.05."""
    d = df.sample(max_rows, random_state=seed) if len(df) > max_rows else df
    if text:
        X, enc = d[text].fillna("").astype(str), TfidfVectorizer(max_features=20000)
    else:
        X, enc = d[list(features)].astype(str), OneHotEncoder(handle_unknown="ignore")
    y = d[label].astype(str)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    acc = cross_val_score(make_pipeline(enc, LogisticRegression(max_iter=1000)), X, y, cv=cv).mean()
    if text:  # the dummy ignores X, so a 2-D stand-in is enough
        X = X.to_frame()
    base = cross_val_score(DummyClassifier(strategy="most_frequent"), X, y, cv=cv).mean()
    gain = acc - base
    return Result("text_label_dependence", "fail" if gain < 0.02 else "warn" if gain < 0.05 else "pass",
                  {"cv_accuracy": round(acc, 4), "majority_baseline": round(base, 4),
                   "gain": round(gain, 4), "rows_used": len(d)},
                  "fail: gain < 0.02; warn: gain < 0.05")


def template_collapse(df, features, label):
    """distinct feature combinations / rows, and whether each combination has a single label.
    fail: ratio < 0.01; warn: ratio < 0.1; else pass. `label_deterministic` is reported either way."""
    k = _key(df, features)
    n_unique = k.nunique()
    deterministic = bool((df.groupby(k)[label].nunique() == 1).all())
    ratio = n_unique / len(df)
    return Result("template_collapse", "fail" if ratio < 0.01 else "warn" if ratio < 0.1 else "pass",
                  {"rows": len(df), "distinct_combinations": int(n_unique),
                   "ratio": round(ratio, 6), "label_deterministic": deterministic},
                  "fail: distinct/rows < 0.01; warn: < 0.1")


SCRIPTS = {"Devanagari": (0x0900, 0x097F), "Gurmukhi": (0x0A00, 0x0A7F), "Gujarati": (0x0A80, 0x0AFF)}


def _script(text):
    """Dominant script of a string. Latin wins unless one Indic script reaches 20% of script letters."""
    counts = {s: 0 for s in [*SCRIPTS, "Latin"]}
    for ch in text:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            counts["Latin"] += 1
        else:
            for s, (lo, hi) in SCRIPTS.items():
                if lo <= ord(ch) <= hi:
                    counts[s] += 1
    total = sum(counts.values())
    if total == 0:
        return "none"
    indic = max(SCRIPTS, key=counts.get)
    return indic if counts[indic] / total >= 0.2 else "Latin"


def language_label_check(df, text, language, expected_script):
    """Compare the script of `text` to expected_script[declared language] (dict, e.g.
    {"Hindi": "Devanagari"}). Rows whose language is not in the map are skipped.
    fail: mismatch rate > 0.10; warn: > 0.01."""
    d = df[df[language].isin(expected_script)]
    got = d[text].fillna("").astype(str).map(_script)
    bad = got != d[language].map(expected_script)
    rate = float(bad.mean()) if len(d) else 0.0
    per_lang = bad.groupby(d[language]).agg(["sum", "size"])
    return Result("language_label_check", "fail" if rate > 0.10 else "warn" if rate > 0.01 else "pass",
                  {"rows_checked": len(d), "mismatches": int(bad.sum()), "mismatch_rate": round(rate, 4),
                   "per_language": {k: {"mismatches": int(r["sum"]), "rows": int(r["size"])}
                                    for k, r in per_lang.iterrows()},
                   "detected_script_counts": got.value_counts().to_dict()},
                  "fail: mismatch rate > 0.10; warn: > 0.01")


def split_overlap(train, test, features, label):
    """Test rows whose feature combination occurs in train (`feature_overlap_rate`), test rows whose
    features AND label occur in train (`exact_duplicate_rate`), and how often the test label equals the
    train majority label for overlapping rows (`label_agreement`). Also train_duplicate_rate: share of
    train rows repeating an earlier feature combination.
    fail: feature_overlap_rate > 0.20; warn: > 0.05 or label_agreement < 0.9."""
    kt, ke = _key(train, features), _key(test, features)
    ov = ke.isin(set(kt))
    cnt = pd.DataFrame({"k": kt, "y": train[label].astype(str)}).value_counts().reset_index()
    maj = cnt.drop_duplicates("k").set_index("k")["y"]  # value_counts is sorted, so first row per key is the mode
    agree = float((test.loc[ov, label].astype(str).values == ke[ov].map(maj).values).mean()) if ov.any() else None
    pairs = set(zip(kt, train[label].astype(str)))
    exact = float(pd.Series(list(zip(ke, test[label].astype(str)))).isin(pairs).mean())
    rate = float(ov.mean())
    status = "fail" if rate > 0.20 else "warn" if rate > 0.05 or (agree is not None and agree < 0.9) else "pass"
    return Result("split_overlap", status,
                  {"train_rows": len(train), "test_rows": len(test),
                   "feature_overlap_rate": round(rate, 4), "exact_duplicate_rate": round(exact, 4),
                   "label_agreement": None if agree is None else round(agree, 4),
                   "train_duplicate_rate": round(float(kt.duplicated().mean()), 4)},
                  "fail: overlap > 0.20; warn: overlap > 0.05 or label agreement < 0.9")


def class_balance(df, label):
    """Majority-class share and rarest-class share. fail: majority > 0.90;
    warn: majority > 0.60 or rarest < 0.01."""
    p = df[label].astype(str).value_counts(normalize=True)
    mj, rare = float(p.iloc[0]), float(p.iloc[-1])
    return Result("class_balance", "fail" if mj > 0.90 else "warn" if mj > 0.60 or rare < 0.01 else "pass",
                  {"classes": len(p), "majority_class": p.index[0], "majority_share": round(mj, 4),
                   "rarest_class": p.index[-1], "rarest_share": round(rare, 4)},
                  "fail: majority > 0.90; warn: majority > 0.60 or rarest < 0.01")
