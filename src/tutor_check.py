import csv
import io
import os

import numpy as np
import pandas as pd

from rewrite_bloom import BLOOM_LEVELS, OFFICIAL, mean_ci

GENERATION = os.path.join(OFFICIAL, "generation")
GENERATIONS = os.path.join(GENERATION, "step8_test_generations.csv")
HUMAN_KEY = os.path.join(GENERATION, "step9_human_key.csv")
HUMAN_LABELS = os.path.join(GENERATION, "labels")

TUTOR_VERSIONS = {"A": "target level + book text (full tutor)",
                  "B": "target level, no book text",
                  "C": "book text, no target level"}


# the saved tutor questions + BERT

def read_generations(path=GENERATIONS):
    return pd.read_csv(path, dtype=str).fillna("")


def tutor_levels(bert, replies):
    """BERT level of every tutor question: hit (= target level), within one level, difference (tutor - target).
    Only replies that are a question get a level; redirects and format failures stay empty (left out)."""
    out = replies.copy()
    asked = out["decision"] == "question"
    levels, confs = bert.predict(out.loc[asked, "tutor_reply"].tolist())
    out.loc[asked, "tutor_level"], out.loc[asked, "tutor_conf"] = levels, confs
    rank = {level: i for i, level in enumerate(BLOOM_LEVELS)}
    diff = out.loc[asked, "tutor_level"].map(rank) - out.loc[asked, "target_level"].map(rank)
    out.loc[asked, "level_diff"] = diff
    out.loc[asked, "level_hit"] = (diff == 0).astype(float)
    out.loc[asked, "within_one"] = (diff.abs() <= 1).astype(float)
    checked = asked & (out["checked_level"] != "")      # the question's level checked by a person, not only BERT's
    out.loc[checked, "checked_hit"] = (out.loc[checked, "tutor_level"] == out.loc[checked, "checked_level"]).astype(float)
    return out


def version_summary(scored, metrics=("level_hit", "checked_hit", "within_one")):
    
    part = scored[scored["kind"] == "course"]
    rows = []
    for version, g in part.groupby("version", sort=True):
        row = {"version": version, "what": TUTOR_VERSIONS[version],
               "replies": int((g["decision"] == "question").sum()), "of": len(g)}
        for m in metrics:
            per_question = g.dropna(subset=[m]).groupby("id")[m].mean()
            mean, low, high = mean_ci(per_question)
            row[m] = f"{mean:.2f} [{low:.2f}, {high:.2f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def version_difference(scored, metric="level_hit", first="A", second="C"):
    
    part = scored[(scored["kind"] == "course") & scored["version"].isin([first, second])].dropna(subset=[metric])
    both = part.pivot_table(index=["id", "wording"], columns="version", values=metric).dropna()
    per_question = (both[first] - both[second]).groupby(level="id").mean()
    mean, low, high = mean_ci(per_question)
    return {"metric": metric, "compared": f"{first} - {second}", "questions": len(per_question),
            "first": round(both[first].mean(), 3), "second": round(both[second].mean(), 3),
            "difference": round(mean, 3), "95% CI": f"[{low:.3f}, {high:.3f}]",
            "clear": "yes" if low > 0 or high < 0 else "no"}


def level_kappa(scored):
    """Cohen's kappa with linear weights between the target level and BERT's level of the tutor's question."""
    from sklearn.metrics import cohen_kappa_score
    part = scored[(scored["kind"] == "course") & (scored["decision"] == "question")]
    return pd.Series({v: round(cohen_kappa_score(g["target_level"], g["tutor_level"], labels=BLOOM_LEVELS,
                                                 weights="linear"), 3) for v, g in part.groupby("version")},
                     name="kappa (target vs BERT)")


def per_level_hit(scored, version="A"):
    """Level hit of one version per target level, as 'hits/replies (share)' (both wordings, course questions)."""
    part = scored[(scored["kind"] == "course") & (scored["version"] == version)].dropna(subset=["level_hit"])
    out = {}
    for level in BLOOM_LEVELS + ["All"]:
        g = part if level == "All" else part[part["target_level"] == level]
        out[level] = f"{int(g['level_hit'].sum())}/{len(g)} ({g['level_hit'].mean():.2f})" if len(g) else "-"
    return pd.Series(out, name=f"level hit, version {version}")


# the blind human check (60 rows)

HUMAN_FIELDS = ["bloom", "leak", "grounded", "guidance", "note"]


def read_human_labels(path):
    """A labelled sheet (agreed or one labeller's). The header is the first line whose first cell is 'row' (one
    sheet has an instruction line above it). Columns your_* / human_* -> bloom, leak, grounded, guidance, note."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    lines = list(csv.reader(io.StringIO(text)))
    start = next(i for i, line in enumerate(lines) if line and line[0].strip() == "row")
    sheet = pd.read_csv(io.StringIO(text), dtype=str, skiprows=start).fillna("")
    sheet = sheet.rename(columns=lambda c: c.replace("your_", "").replace("human_", ""))
    for c in ("bloom", "leak", "grounded", "guidance"):
        sheet[c] = sheet[c].str.strip().str.lower().str.replace(r"\s*/\s*", "/", regex=True)
        sheet[c] = sheet[c].replace({"partially": "partly"})
    sheet["bloom"] = sheet["bloom"].str.capitalize()
    return sheet


def join_human(sheet, scored, key_path=HUMAN_KEY):
    """Sheet + hidden key (id, wording, version) + target level and BERT's level of the same tutor question."""
    key = pd.read_csv(key_path, dtype=str)
    auto = scored[["id", "wording", "version", "target_level", "checked_level", "tutor_level", "level_hit"]]
    out = sheet.merge(key, on="row").merge(auto, on=["id", "wording", "version"], how="left")
    assert len(out) == len(sheet), "key / replies do not match the sheet"
    out["human_hit"] = (out["bloom"] == out["target_level"]).astype(float).where(out["bloom"].isin(BLOOM_LEVELS))
    return out


def human_agreement(labelled):
    """BERT vs the humans and target vs the humans on the Bloom level of the tutor's question: rows, share of exact
    matches, Cohen's kappa (linear). Empty or double human labels are left out."""
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for name, auto in [("BERT level vs human", "tutor_level"), ("target level vs human", "target_level")]:
        part = labelled[labelled["bloom"].isin(BLOOM_LEVELS) & labelled[auto].isin(BLOOM_LEVELS)]
        rows.append({"check": name, "rows": len(part), "same": int((part["bloom"] == part[auto]).sum()),
                     "share": round((part["bloom"] == part[auto]).mean(), 2),
                     "kappa (linear)": round(cohen_kappa_score(part["bloom"], part[auto], labels=BLOOM_LEVELS,
                                                               weights="linear"), 3)})
    return pd.DataFrame(rows)


def human_version_difference(labelled, metric="human_hit", first="A", second="C"):
    """first minus second on the human sheet, paired by question (20 questions x 3 versions), 95% bootstrap CI."""
    wide = labelled.pivot_table(index="id", columns="version", values=metric).dropna(subset=[first, second])
    diff = wide[first] - wide[second]
    mean, low, high = mean_ci(diff)
    return {"metric": metric, "compared": f"{first} - {second}", "questions": len(diff),
            "first": round(wide[first].mean(), 3), "second": round(wide[second].mean(), 3),
            "difference": round(mean, 3), "95% CI": f"[{low:.3f}, {high:.3f}]",
            "clear": "yes" if low > 0 or high < 0 else "no"}


def human_vs_bert(labelled):
    """Confusion table: rows = the humans' agreed level, columns = BERT's level of the same tutor question."""
    part = labelled[labelled["bloom"].isin(BLOOM_LEVELS)]
    return (pd.crosstab(part["bloom"].rename("human"), part["tutor_level"].rename("BERT"))
            .reindex(index=BLOOM_LEVELS, columns=BLOOM_LEVELS, fill_value=0))


#agreement of the two labellers (before discussion)

def labeller_agreement(first, second, field="bloom"):
    """Agreement of the two independent labellers on one field, as in the original analysis: rows that are empty for
    either labeller are left out, rows with a double label (e.g. 'understand/apply') too; kappa linear for the ordered
    labels (Bloom, leak, guidance), unweighted otherwise."""
    from sklearn.metrics import cohen_kappa_score
    assert first["tutor_question"].equals(second["tutor_question"]), "the two sheets have different rows"
    a, b = first[field].str.lower(), second[field].str.lower()
    both = (a != "") & (b != "")
    double = both & (a.str.contains("/") | b.str.contains("/"))
    a, b = a[both & ~double], b[both & ~double]
    order = {"bloom": [l.lower() for l in BLOOM_LEVELS], "leak": ["no", "partly", "yes"],
             "guidance": ["no", "partly", "yes"]}.get(field)
    weights = "linear" if order else None
    labels = order or sorted(set(a) | set(b))
    kappa = (cohen_kappa_score(a, b, labels=labels, weights=weights)
             if a.nunique() > 1 and b.nunique() > 1 else np.nan)
    return {"field": field, "rows": len(a), "left out (empty)": int((~both).sum()),
            "left out (double label)": int(double.sum()), "same": round((a == b).mean(), 2),
            "kappa": round(kappa, 2) if kappa == kappa else "n/a (one label only)",
            "weights": weights or "none"}
