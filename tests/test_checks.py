import numpy as np
import pandas as pd

from triage_audit import (class_balance, label_alias, language_label_check, run_all,
                          split_overlap, template_collapse, text_label_dependence, write_markdown)


def test_alias_identical_fails():
    df = pd.DataFrame({"u": list("abcab"), "s": list("abcab")})
    assert label_alias(df, "u", "s").status == "fail"


def test_alias_bijection_fails_independent_passes():
    bij = pd.DataFrame({"u": ["lo", "hi", "lo"], "s": ["1", "2", "1"]})
    r = label_alias(bij, "u", "s")
    assert r.metrics["bijection"] and not r.metrics["identical"] and r.status == "fail"
    ind = pd.DataFrame({"u": ["a", "a", "b", "b"], "s": ["x", "y", "x", "y"]})
    assert label_alias(ind, "u", "s").status == "pass"


def test_dependence_random_labels_is_majority_level():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"s1": rng.choice(list("abcde"), 2000), "s2": rng.choice(list("vwxyz"), 2000),
                       "y": rng.choice(["lo", "mid", "hi"], 2000)})
    r = text_label_dependence(df, "y", features=["s1", "s2"])
    assert r.status == "fail" and abs(r.metrics["gain"]) < 0.05


def test_dependence_true_signal_passes_and_text_mode():
    rng = np.random.default_rng(0)
    s = rng.choice(list("abcd"), 1000)
    df = pd.DataFrame({"s": s, "y": np.where(np.isin(s, ["a", "b"]), "hi", "lo"),
                       "t": ["word_" + v for v in s]})
    assert text_label_dependence(df, "y", features=["s"]).status == "pass"
    assert text_label_dependence(df, "y", text="t").status == "pass"


def test_template_collapse():
    df = pd.DataFrame({"a": ["x", "y"] * 500, "y": ["1", "2"] * 500})
    r = template_collapse(df, ["a"], "y")
    assert r.status == "fail" and r.metrics["label_deterministic"] and r.metrics["distinct_combinations"] == 2
    uniq = pd.DataFrame({"a": [str(i) for i in range(50)], "y": ["1", "2"] * 25})
    assert template_collapse(uniq, ["a"], "y").status == "pass"


def test_language_check_counts_mismatches():
    df = pd.DataFrame({"t": ["hello there", "मुझे बुखार है", "hello again", "मुझे दर्द है"],
                       "l": ["English", "Hindi", "Hindi", "English"]})
    r = language_label_check(df, "t", "l", {"English": "Latin", "Hindi": "Devanagari"})
    assert r.metrics["mismatches"] == 2 and r.status == "fail"


def test_split_overlap():
    train = pd.DataFrame({"f": ["a", "a", "b", "c"], "y": ["1", "1", "2", "3"]})
    test = pd.DataFrame({"f": ["a", "b", "z", "q"], "y": ["1", "9", "1", "1"]})
    r = split_overlap(train, test, ["f"], "y")
    assert r.metrics["feature_overlap_rate"] == 0.5 and r.metrics["exact_duplicate_rate"] == 0.25
    assert r.metrics["label_agreement"] == 0.5 and r.metrics["train_duplicate_rate"] == 0.25
    assert r.status == "fail"
    clean = split_overlap(train, test.assign(f=["x", "y", "z", "q"]), ["f"], "y")
    assert clean.status == "pass" and clean.metrics["label_agreement"] is None


def test_class_balance():
    r = class_balance(pd.DataFrame({"y": ["a"] * 95 + ["b"] * 5}), "y")
    assert r.status == "fail" and r.metrics["majority_share"] == 0.95 and r.metrics["rarest_share"] == 0.05
    assert class_balance(pd.DataFrame({"y": list("abab")}), "y").status == "pass"


def test_run_all_and_markdown(tmp_path):
    df = pd.DataFrame({"u": list("abab") * 50, "s": list("abab") * 50, "f": list("xyxy") * 50})
    res = run_all(df, {"label": "u", "alias_label": "s", "features": ["f"]}, test=df)
    assert [r.name for r in res] == ["label_alias", "text_label_dependence", "template_collapse",
                                     "split_overlap", "class_balance"]
    write_markdown(res, tmp_path / "r.md", "t", "cmd")
    assert "label_alias | FAIL" in (tmp_path / "r.md").read_text(encoding="utf-8")
