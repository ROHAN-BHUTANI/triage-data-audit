import json
from dataclasses import asdict

from . import checks


def run_all(df, config, test=None):
    """Run every check whose config keys are present. df is the (train) frame; `test` enables split_overlap.
    config keys: label; alias_label; features; dependence_text (TF-IDF mode, overrides features);
    text and language (for the script check); expected_script; overlap_features;
    seed; max_rows."""
    c, out = config, []
    if "alias_label" in c:
        out.append(checks.label_alias(df, c["label"], c["alias_label"]))
    if c.get("features") or c.get("dependence_text"):
        out.append(checks.text_label_dependence(df, c["label"], c.get("features"), c.get("dependence_text"),
                                                c.get("seed", 0), max_rows=c.get("max_rows", 50000)))
    if c.get("features"):
        out.append(checks.template_collapse(df, c["features"], c["label"]))
    if c.get("language") and c.get("text"):
        out.append(checks.language_label_check(df, c["text"], c["language"], c["expected_script"]))
    ov = c.get("overlap_features", c.get("features"))
    if test is not None and ov:
        out.append(checks.split_overlap(df, test, ov, c["label"]))
    out.append(checks.class_balance(df, c["label"]))
    return out


def write_json(results, path, command=""):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"command": command, "results": [asdict(r) for r in results]}, f, indent=2, default=str)


def write_markdown(results, path, title, command=""):
    lines = [f"# {title}", "", f"Command: `{command}`", "",
             "| check | status | threshold |", "|---|---|---|"]
    lines += [f"| {r.name} | {r.status.upper()} | {r.threshold} |" for r in results]
    for r in results:
        lines += ["", f"## {r.name}: {r.status.upper()}", ""]
        lines += [f"- {k}: {v}" for k, v in r.metrics.items()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
