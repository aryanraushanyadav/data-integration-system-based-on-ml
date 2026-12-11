"""
ML-based error detection and correction for an isolated (offline) data-integration pipeline.
Dataset: Hospital quality data (dirty.csv vs clean.csv, 1000 rows x 19 attributes).

Stage 1  Error DETECTION  : Random Forest classifier on per-cell features (supervised, 5-fold CV by row)
Stage 2  Error CORRECTION : candidate generation + scoring (edit distance, frequency, cross-column support)
Needs only pandas, numpy, scikit-learn, matplotlib -> installable offline from a local wheel mirror.

Usage: python hospital_data_cleaning_ml.py --dirty dirty.csv --clean clean.csv --out outputs/
"""
import argparse, json, math, os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42


# ----------------------------------------------------------------------------- data
def load(dirty_path, clean_path):
    d = pd.read_csv(dirty_path, dtype=str, keep_default_na=False)
    c = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
    c.columns = d.columns                      # clean.csv uses CamelCase names; same column order
    d, c = d.drop(columns="index"), c.drop(columns="index")
    return d, c


# ----------------------------------------------------------------------------- stage 1: features
def column_value_stats(col):
    """Per-unique-value features for one column (computed once, then looked up per cell)."""
    counts = Counter(col)
    n = len(col)
    lens = col.str.len()
    med_len = lens.median()
    char_freq = Counter(ch for v, k in counts.items() for ch in v for _ in range(k))
    tot_chars = sum(char_freq.values())
    by_len = defaultdict(list)
    for v in counts:
        by_len[len(v)].append(v)
    stats = {}
    for v, k in counts.items():
        # nearest MORE frequent value of equal length (typos are substitutions)
        best_m, best_frac_x, best_ratio = 10, 0.0, 0.0
        for w in by_len[len(v)]:
            if counts[w] > k:
                m = sum(a != b for a, b in zip(v, w))
                if m < best_m:
                    mx = sum(a != b and a == "x" for a, b in zip(v, w))
                    best_m, best_frac_x, best_ratio = m, mx / m, math.log(counts[w] / k)
        nll = [-math.log(char_freq[ch] / tot_chars) for ch in v] or [0]
        stats[v] = dict(
            log_cnt=math.log(k), rel_cnt=k / max(counts.values()), uniq_ratio=len(counts) / n,
            length=len(v), len_dev=abs(len(v) - med_len) / max(med_len, 1),
            nll_mean=float(np.mean(nll)), nll_max=float(np.max(nll)),
            n_x=v.count("x"), frac_x=v.count("x") / max(len(v), 1),
            nn_dist=best_m, nn_frac_x=best_frac_x, nn_ratio=best_ratio,
            frac_digit=sum(ch.isdigit() for ch in v) / max(len(v), 1),
        )
    return stats


def fd_agreement(df):
    """For cell (i, A): how strongly do the OTHER columns 'vote' for this value of A?
    agreement(A|B) = share of rows sharing B's value that also carry the same A value."""
    cols = list(df.columns)
    out = {a: np.zeros((len(df), len(cols) - 1)) for a in cols}
    for a in cols:
        for j, b in enumerate([x for x in cols if x != a]):
            same_ab = df.groupby([b, a])[a].transform("size")
            same_b = df.groupby(b)[a].transform("size")
            out[a][:, j] = (same_ab / same_b).values
    return out


def build_features(df):
    cols = list(df.columns)
    fd = fd_agreement(df)
    rows = []
    for a in cols:
        st = column_value_stats(df[a])
        f = pd.DataFrame([st[v] for v in df[a]])
        f["fd_max"], f["fd_mean"] = fd[a].max(1), fd[a].mean(1)
        f["fd_min"], f["fd_med"] = fd[a].min(1), np.median(fd[a], 1)
        f["col"], f["row"] = a, np.arange(len(df))
        rows.append(f)
    F = pd.concat(rows, ignore_index=True)
    col_dummies = pd.get_dummies(F["col"], prefix="col").astype(float)
    X = pd.concat([F.drop(columns=["col", "row"]), col_dummies], axis=1)
    return X, F[["row", "col"]]


X_DROP = ['n_x', 'frac_x', 'nn_frac_x']   # features that directly look for the letter 'x'


def detect(d, c, drop=()):
    X, meta = build_features(d)
    X = X.drop(columns=list(drop))
    y = np.concatenate([(d[a] != c[a]).values for a in d.columns]).astype(int)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=meta["row"]):
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                    n_jobs=-1, random_state=SEED).fit(X.iloc[tr], y[tr])
        oof[te] = rf.predict_proba(X.iloc[te])[:, 1]
    pred = (oof >= 0.5).astype(int)
    rf_full = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                     n_jobs=-1, random_state=SEED).fit(X, y)
    imp = pd.Series(rf_full.feature_importances_, X.columns).sort_values(ascending=False)
    return y, pred, oof, meta, imp


# ----------------------------------------------------------------------------- stage 2: correction
def cooccurrence(d):
    cols = list(d.columns)
    pair, single = {}, {a: Counter(d[a]) for a in cols}
    for a in cols:
        for b in cols:
            if a != b:
                pair[(a, b)] = Counter(zip(d[a], d[b]))
    return pair, single


def correct(d, flagged):
    """flagged: boolean DataFrame (same shape as d). Returns repaired copy."""
    cols = list(d.columns)
    pair, single = cooccurrence(d)
    fixed = d.copy()
    for a in cols:
        cnt = single[a]
        cands_all = [v for v, k in cnt.items() if k >= 2]
        for i in np.where(flagged[a].values)[0]:
            v = d.at[i, a]
            best, best_cost = None, 1e9
            for cnd in cands_all:
                if len(cnd) != len(v) or cnd == v:
                    continue
                hard = sum(p != q and p != "x" for p, q in zip(v, cnd))   # mismatch on a visible char
                soft = sum(p == "x" and q != "x" for p, q in zip(v, cnd))  # 'x' may hide any char
                sup = []
                for b in cols:
                    if b == a:
                        continue
                    vb = d.at[i, b]
                    if single[b][vb] >= 3:                                 # only trust frequent (likely clean) values
                        sup.append(pair[(a, b)][(cnd, vb)] / single[b][vb])
                support = float(np.mean(sup)) if sup else 0.0
                cost = hard + 0.1 * soft - 0.5 * support - 0.02 * math.log(cnt[cnd])
                if cost < best_cost:
                    best, best_cost = cnd, cost
            if best is not None:
                fixed.at[i, a] = best
    return fixed



# ----------------------------------------------------------------------------- stage 2b: learned candidate ranker
def candidate_table(d, flagged):
    """One row per (flagged cell, candidate value) with features for a learned ranker."""
    cols = list(d.columns)
    pair, single = cooccurrence(d)
    recs = []
    for a in cols:
        cnt = single[a]
        top = max(cnt.values())
        cands_all = [v for v, k in cnt.items() if k >= 2]
        for i in np.where(flagged[a].values)[0]:
            v = d.at[i, a]
            cands = [x for x in cands_all if len(x) == len(v) and x != v]
            for cnd in cands:
                r = dict(row=i, col=a, cand=cnd,
                         hard=sum(p != q and p != "x" for p, q in zip(v, cnd)),
                         soft=sum(p == "x" and q != "x" for p, q in zip(v, cnd)),
                         log_cnt=math.log(cnt[cnd]), rel_cnt=cnt[cnd] / top, n_cands=len(cands))
                sup = []
                for b in cols:
                    if b == a:
                        continue
                    vb = d.at[i, b]
                    if single[b][vb] >= 3:
                        x = pair[(a, b)][(cnd, vb)] / single[b][vb]
                        sup.append(x)
                    else:
                        x = -1.0
                    r["sup_" + b] = x
                r["sup_mean"] = float(np.mean(sup)) if sup else 0.0
                r["sup_max"] = float(np.max(sup)) if sup else 0.0
                recs.append(r)
    return pd.DataFrame(recs)


def correct_learned(d, c, flagged):
    """Gradient-boosting ranker over candidates; trained/evaluated with 5-fold CV grouped by row."""
    from sklearn.ensemble import GradientBoostingClassifier
    T = candidate_table(d, flagged)
    T["y"] = [int(c.at[r, a] == v) for r, a, v in zip(T["row"], T["col"], T["cand"])]
    feat = [x for x in T.columns if x not in ("row", "col", "cand", "y")]
    X = pd.concat([T[feat].fillna(-1.0), pd.get_dummies(T["col"], prefix="col").astype(float)], axis=1)
    T["score"] = 0.0
    for tr, te in GroupKFold(n_splits=5).split(X, T["y"], groups=T["row"]):
        m = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=SEED).fit(X.iloc[tr], T["y"].iloc[tr])
        T.loc[T.index[te], "score"] = m.predict_proba(X.iloc[te])[:, 1]
    best = T.loc[T.groupby(["row", "col"])["score"].idxmax()]
    fixed = d.copy()
    for r, a, v in zip(best["row"], best["col"], best["cand"]):
        fixed.at[r, a] = v
    return fixed


# ----------------------------------------------------------------------------- reporting
def prf(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(precision=round(P, 4), recall=round(R, 4), f1=round(F, 4))


def main(a):
    os.makedirs(a.out, exist_ok=True)
    d, c = load(a.dirty, a.clean)
    cols = list(d.columns)
    err = pd.DataFrame({k: d[k] != c[k] for k in cols})
    eq_len = np.mean([len(x) == len(y) for k in cols for x, y in zip(d[k][err[k]], c[k][err[k]])])
    res = dict(rows=len(d), cols=len(cols), cells=d.size, error_cells=int(err.values.sum()),
               error_rate_pct=round(100 * err.values.mean(), 2), rows_with_errors=int(err.any(axis=1).sum()),
               errors_same_length_as_truth_pct=round(100 * eq_len, 1))

    y, pred, proba, meta, imp = detect(d, c)
    res["baseline_contains_x"] = prf(y, np.concatenate([d[k].str.contains("x").values for k in cols]).astype(int))
    res["detection_rf"] = prf(y, pred)
    y2, pred2, _, _, _ = detect(d, c, drop=X_DROP)   # ablation: model may not look for 'x'
    res["detection_rf_no_x_features"] = prf(y2, pred2)
    flagged = pd.DataFrame(pred.reshape(len(cols), len(d)).T.astype(bool), columns=cols)
    res["per_column_detection"] = {k: dict(true_errors=int(err[k].sum()), detected=int((flagged[k] & err[k]).sum()),
                                           false_alarms=int((flagged[k] & ~err[k]).sum())) for k in cols}
    res["top_features"] = {k: round(float(v), 4) for k, v in imp.head(10).items()}

    fixed = correct(d, flagged)
    ok = flagged & err
    corr_ok = sum(int((fixed.loc[ok[k], k] == c.loc[ok[k], k]).sum()) for k in cols)
    remaining = int(sum((fixed[k] != c[k]).sum() for k in cols))
    res["correction"] = dict(true_errors_flagged=int(ok.values.sum()), repaired_exactly=corr_ok,
                             repair_accuracy_on_flagged=round(corr_ok / max(int(ok.values.sum()), 1), 4),
                             errors_before=int(err.values.sum()), errors_after=remaining,
                             cell_accuracy_before=round(1 - err.values.mean(), 4),
                             cell_accuracy_after=round(1 - remaining / d.size, 4),
                             error_reduction_pct=round(100 * (1 - remaining / err.values.sum()), 1))
    fixed.to_csv(os.path.join(a.out, "cleaned_by_ml.csv"), index_label="index")

    # learned ranker (stage 2b): compare with the hand-weighted cost above
    fixed2 = correct_learned(d, c, flagged)
    corr2 = sum(int((fixed2.loc[ok[k], k] == c.loc[ok[k], k]).sum()) for k in cols)
    rem2 = int(sum((fixed2[k] != c[k]).sum() for k in cols))
    res["correction_learned_ranker"] = dict(repaired_exactly=corr2,
        repair_accuracy_on_flagged=round(corr2 / max(int(ok.values.sum()), 1), 4),
        errors_before=int(err.values.sum()), errors_after=rem2,
        cell_accuracy_after=round(1 - rem2 / d.size, 4),
        error_reduction_pct=round(100 * (1 - rem2 / err.values.sum()), 1),
        remaining_by_column={k: int((fixed2[k] != c[k]).sum()) for k in cols if (fixed2[k] != c[k]).sum()})
    fixed2.to_csv(os.path.join(a.out, "cleaned_by_ml_learned_ranker.csv"), index_label="index")
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)

    # figures
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    e = err.sum().sort_values()
    ax.barh(e.index, e.values, color="#2b6cb0"); ax.set_xlabel("Erroneous cells"); ax.set_title("Errors per attribute (dirty.csv)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_errors_per_column.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names, w = ["Precision", "Recall", "F1"], 0.27
    xs = np.arange(3)
    ax.bar(xs - w / 2 - 0.0, list(res["baseline_contains_x"].values()), w, label="Rule: contains 'x'", color="#a0aec0")
    ax.bar(xs + w / 2, list(res["detection_rf"].values()), w, label="Random Forest", color="#2b6cb0")
    ax.bar(xs + 1.5 * w, list(res["detection_rf_no_x_features"].values()), w, label="RF without 'x' features", color="#2f855a")
    ax.set_xticks(xs + w / 2); ax.set_xticklabels(names); ax.set_ylim(0, 1.08); ax.legend(frameon=False)
    ax.set_title("Error detection (5-fold CV)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_detection.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.bar(["Before", "After ML\ncleaning"], [res["correction"]["errors_before"], remaining], color=["#c53030", "#2f855a"])
    for i, v in enumerate([res["correction"]["errors_before"], remaining]):
        ax.text(i, v + 6, str(v), ha="center")
    ax.set_ylabel("Erroneous cells"); ax.set_title("Residual errors vs ground truth")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_before_after.png"), dpi=160); plt.close(fig)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirty", default="/mnt/user-data/uploads/dirty.csv")
    ap.add_argument("--clean", default="/mnt/user-data/uploads/clean.csv")
    ap.add_argument("--out", default="/mnt/user-data/outputs/results")
    main(ap.parse_args())
