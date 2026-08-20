"""Recovery vs 15 synthetic drivers, stability, TreeSHAP×meta comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from npl.catalogs import DRIVERS, SINK_DRIVERS, SOURCE_DRIVERS, score_name
from npl.stacking import StackingResult


def recovery_at_k(ranking: pd.DataFrame, k: int = 15, drivers=None) -> dict:
    drivers = set(drivers or DRIVERS)
    # one row per feature: shared columns (is_fzn_risk_segm) must not inflate recall
    uniq = ranking.drop_duplicates(subset=["feature"], keep="first")
    top = uniq.head(k)
    hit = [f for f in top["feature"] if f in drivers]
    ranks = []
    feat_pos = {f: i + 1 for i, f in enumerate(uniq["feature"].tolist())}
    for d in drivers:
        ranks.append(feat_pos.get(d, 10_000))
    return {
        "k": k,
        "precision": len(hit) / k,
        "recall": len(hit) / len(drivers),
        "hits": hit,
        "median_rank": float(np.median(ranks)),
    }


def recovery_multi(rankings: list[pd.DataFrame], k: int = 15) -> pd.DataFrame:
    rows = [recovery_at_k(r, k=k) for r in rankings]
    return pd.DataFrame(rows)


def stability_leaders(rankings: list[pd.DataFrame], domain_tables: list[pd.DataFrame] | None = None):
    feat_counts = {}
    domain_counts = {}
    for r in rankings:
        top = r.iloc[0]["feature"] if len(r) else None
        if top:
            feat_counts[top] = feat_counts.get(top, 0) + 1
        if "domain" in r.columns and len(r):
            # domain leader by summed |credit|
            g = r.groupby("domain")["abs_credit"].sum().sort_values(ascending=False)
            d = g.index[0]
            domain_counts[d] = domain_counts.get(d, 0) + 1
    return {"feature_top1": feat_counts, "domain_top1": domain_counts}


def treeshap_domain_contribs(stacking: StackingResult, X: pd.DataFrame, idx: int) -> pd.DataFrame:
    """Heuristic TreeSHAP(module) × meta score-to-target weight. Not conservation-safe."""
    rows = []
    meta_dm = xgb.DMatrix(X.iloc[[idx]][stacking.meta_features])
    contribs = stacking.meta_booster.predict(meta_dm, pred_contribs=True)[0]
    meta_w = {feat: contribs[i] for i, feat in enumerate(stacking.meta_features)}
    intercept = contribs[-1]
    for spec in stacking.specs:
        col = score_name(spec.domain)
        w = meta_w.get(col, 0.0)
        dm = xgb.DMatrix(X.iloc[[idx]][spec.features])
        dcontrib = spec.booster.predict(dm, pred_contribs=True)[0]
        denom = dcontrib[:-1].sum()
        for i, feat in enumerate(spec.features):
            raw = dcontrib[i]
            scaled = w * raw / denom if abs(denom) > 1e-12 else 0.0
            rows.append({
                "feature": feat,
                "domain": spec.domain,
                "treeshap_logit": float(raw),
                "meta_weight": float(w),
                "credit_heuristic": float(scaled),
                "abs_credit": abs(float(scaled)),
            })
    tbl = pd.DataFrame(rows).sort_values("abs_credit", ascending=False).reset_index(drop=True)
    tbl.attrs["meta_intercept"] = float(intercept)
    return tbl


def recovery_sources_sinks(ranking: pd.DataFrame, k: int = 15) -> dict:
    rec_all = recovery_at_k(ranking, k=k, drivers=DRIVERS)
    rec_src = recovery_at_k(ranking, k=k, drivers=SOURCE_DRIVERS)
    rec_sink = recovery_at_k(ranking, k=k, drivers=SINK_DRIVERS)
    return {
        "all_precision": rec_all["precision"],
        "all_recall": rec_all["recall"],
        "all_median_rank": rec_all["median_rank"],
        "source_recall": rec_src["recall"],
        "sink_recall": rec_sink["recall"],
        "hits": rec_all["hits"],
    }


def rank_overlap(a: pd.DataFrame, b: pd.DataFrame, k: int = 15) -> dict:
    fa = list(dict.fromkeys(a.drop_duplicates("feature")["feature"].tolist()))
    fb = list(dict.fromkeys(b.drop_duplicates("feature")["feature"].tolist()))
    top_a, top_b = set(fa[:k]), set(fb[:k])
    merged = a.drop_duplicates("feature").merge(
        b.drop_duplicates("feature")[["feature", "abs_credit"]],
        on="feature", how="inner", suffixes=("_a", "_b"),
    )
    spear = None
    if "credit_to_score" in a.columns and "credit" in b.columns:
        m2 = a.drop_duplicates("feature").merge(
            b.drop_duplicates("feature")[["feature", "credit"]],
            on="feature", how="inner",
        )
        if len(m2) > 5:
            spear = float(m2["credit_to_score"].corr(m2["credit"], method="spearman"))
    elif "credit" in a.columns and "credit" in b.columns:
        m2 = a.drop_duplicates("feature").merge(
            b.drop_duplicates("feature")[["feature", "credit"]],
            on="feature", how="inner", suffixes=("_a", "_b"),
        )
        if len(m2) > 5:
            spear = float(m2["credit_a"].corr(m2["credit_b"], method="spearman"))
    return {
        "overlap": len(top_a & top_b),
        "jaccard": len(top_a & top_b) / max(len(top_a | top_b), 1),
        "spearman": spear,
    }


def stacking_predict_fn(stacking: StackingResult, feature_names: list[str]):
    """P(NPL) from raw features through domain scores + meta. KernelSHAP input."""
    def f(X):
        if isinstance(X, pd.DataFrame):
            frame = X.reindex(columns=feature_names)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            frame = pd.DataFrame(arr, columns=feature_names)
        scores = {score_name(spec.domain): spec.predict(frame) for spec in stacking.specs}
        meta = pd.DataFrame(scores)
        for col in stacking.meta_features:
            if col not in meta.columns:
                meta[col] = frame[col].to_numpy(dtype=float)
        return stacking.meta_booster.predict(xgb.DMatrix(meta[stacking.meta_features]))

    return f


def kernelshap_rankings(stacking: StackingResult, bg: pd.DataFrame, fg: pd.DataFrame,
                        feature_names: list[str], nsamples: int = 2048) -> tuple[list[pd.DataFrame], dict]:
    """Independent KernelSHAP of P(NPL) as a function of raw features (not scores)."""
    import shap

    f = stacking_predict_fn(stacking, feature_names)
    bg_x = bg[feature_names]
    fg_x = fg[feature_names]
    explainer = shap.KernelExplainer(f, bg_x, link="identity")
    sv = explainer.shap_values(
        fg_x,
        nsamples=nsamples,
        l1_reg=f"num_features({len(feature_names)})",
        silent=False,
    )
    if hasattr(sv, "values"):
        sv = sv.values
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    preds = f(fg_x)
    tables = []
    gaps = []
    for i in range(len(fg_x)):
        credit = sv[i]
        pred = float(np.asarray(preds).ravel()[i])
        gaps.append(float(credit.sum() + expected - pred))
        tbl = pd.DataFrame({
            "feature": feature_names,
            "credit": credit,
            "abs_credit": np.abs(credit),
        }).sort_values("abs_credit", ascending=False).reset_index(drop=True)
        tables.append(tbl)
    meta = {
        "expected_value": expected,
        "nsamples": nsamples,
        "max_conservation_gap": float(np.max(np.abs(gaps))) if gaps else 0.0,
        "mean_conservation_gap": float(np.mean(np.abs(gaps))) if gaps else 0.0,
    }
    return tables, meta


def domain_auc_table(stacking: StackingResult) -> pd.DataFrame:
    y = stacking.y
    rows = []
    for spec in stacking.specs:
        rows.append({
            "domain": spec.domain,
            "n_features": len(spec.features),
            "n_drivers": sum(f in DRIVERS for f in spec.features),
            "auc": spec.auc,
        })
    rows.append({
        "domain": "meta",
        "n_features": len(stacking.meta_features),
        "n_drivers": 1,
        "auc": stacking.auc_meta,
    })
    return pd.DataFrame(rows)
