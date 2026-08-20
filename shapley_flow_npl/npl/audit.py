"""Recovery vs 15 synthetic drivers, stability, TreeSHAP×meta comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from npl.catalogs import DRIVERS, score_name
from npl.flow_utils import sf_ranking_table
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
