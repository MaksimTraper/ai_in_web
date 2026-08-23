"""Recovery 15 синтетических драйверов, стабильность, TreeSHAP×meta, KernelSHAP."""

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from npl.catalogs import DRIVERS, SINK_DRIVERS, SOURCE_DRIVERS, score_name
from npl.stacking import StackingResult


def recovery_at_k(ranking: pd.DataFrame, k: int = 15, drivers=None) -> dict:
    """Precision/recall@k и медианный ранг драйверов.

    Shared-колонка (``is_fzn_risk_segm``) не раздувает recall:
    оставляем первую строку признака.

    Args:
        ranking (DataFrame): таблица с колонкой ``feature``, уже
            отсортированная по |credit| убыв.
        k (int): размер топа (по умолчанию 15 драйверов).
        drivers: множество имён ground-truth; по умолчанию ``DRIVERS``.

    Returns:
        dict: ``k``, ``precision``, ``recall``, ``hits``, ``median_rank``.
    """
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


def recovery_multi(rankings: List[pd.DataFrame], k: int = 15) -> pd.DataFrame:
    """``recovery_at_k`` по списку клиентских рейтингов.

    Args:
        rankings: список таблиц как у ``sf_ranking_table``.
        k (int): размер топа.

    Returns:
        DataFrame: одна строка на клиента.
    """
    rows = [recovery_at_k(r, k=k) for r in rankings]
    return pd.DataFrame(rows)


def stability_leaders(rankings: List[pd.DataFrame], domain_tables: Optional[List[pd.DataFrame]] = None):
    """Частота top-1 признака и top-1 домена по |credit|.

    Args:
        rankings: клиентские рейтинги с колонками ``feature`` / ``domain``.
        domain_tables: не используется (оставлен для совместимости).

    Returns:
        dict: ``feature_top1`` и ``domain_top1`` — счётчики.
    """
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


def recovery_from_matrix(features, values, k: int = 15) -> pd.DataFrame:
    """Построчный ranking матрицы: recall, source/sink recall, top1.

    Args:
        features: имена столбцов матрицы ``values``.
        values (ndarray): кредиты shape ``(n_clients, n_features)``.
        k (int): размер топа.

    Returns:
        DataFrame: precision/recall/median_rank/source_recall/sink_recall/top1/hits.
    """
    feat = np.asarray(features)
    absv = np.abs(np.asarray(values, dtype=float))
    order = np.argsort(-absv, axis=1)
    driver_list = list(DRIVERS)
    driver_set = set(driver_list)
    src_set, sink_set = set(SOURCE_DRIVERS), set(SINK_DRIVERS)
    rows = []
    for i in range(absv.shape[0]):
        ranked = feat[order[i]]
        top = ranked[:k]
        hit = [f for f in top if f in driver_set]
        pos = {f: j + 1 for j, f in enumerate(ranked)}
        ranks = [pos.get(d, 10_000) for d in driver_list]
        rows.append({
            "precision": len(hit) / k,
            "recall": len(hit) / len(driver_list),
            "median_rank": float(np.median(ranks)),
            "source_recall": sum(f in src_set for f in top) / max(len(src_set), 1),
            "sink_recall": sum(f in sink_set for f in top) / max(len(sink_set), 1),
            "top1": str(ranked[0]),
            "hits": ",".join(hit),
        })
    return pd.DataFrame(rows)


def ranking_from_row(features, values_row) -> pd.DataFrame:
    """Строка матрицы → таблица ``feature`` / ``credit`` / ``abs_credit``.

    Args:
        features: имена признаков.
        values_row: вектор кредитов той же длины.

    Returns:
        DataFrame, сорт по ``abs_credit`` убыв.
    """
    return pd.DataFrame({
        "feature": np.asarray(features),
        "credit": np.asarray(values_row, dtype=float),
        "abs_credit": np.abs(np.asarray(values_row, dtype=float)),
    }).sort_values("abs_credit", ascending=False).reset_index(drop=True)


def summarize_recovery(df: pd.DataFrame) -> pd.DataFrame:
    """mean/std/median метрик recovery по колонке ``method``.

    Args:
        df (DataFrame): вывод ``recovery_from_matrix`` плюс колонка ``method``.

    Returns:
        DataFrame: агрегат по методам.
    """
    metrics = ["precision", "recall", "median_rank", "source_recall", "sink_recall"]
    g = df.groupby("method")[metrics].agg(["mean", "std", "median"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def driver_rank_stats(features, values, k: int = 15, drivers=None) -> pd.DataFrame:
    """По драйверу: mean/median rank и hit@k по клиентам.

    Args:
        features: имена столбцов матрицы.
        values (ndarray): кредиты ``(n_clients, n_features)``.
        k (int): порог hit@k.
        drivers: список драйверов; по умолчанию ``DRIVERS``.

    Returns:
        DataFrame: одна строка на драйвер, сорт по mean_rank.
    """
    feat = np.asarray(features)
    pos = {f: j for j, f in enumerate(feat)}
    absv = np.abs(np.asarray(values, dtype=float))
    order = np.argsort(-absv, axis=1)
    ranks = np.empty_like(order)
    n_clients, n_feat = order.shape
    ranks[np.arange(n_clients)[:, None], order] = np.arange(n_feat)[None, :] + 1
    rows = []
    for d in list(drivers or DRIVERS):
        if d not in pos:
            rows.append({
                "feature": d, "mean_rank": 10_000.0, "median_rank": 10_000.0,
                "hit_at_k": 0.0, "k": k,
            })
            continue
        r = ranks[:, pos[d]]
        rows.append({
            "feature": d,
            "mean_rank": float(r.mean()),
            "median_rank": float(np.median(r)),
            "hit_at_k": float((r <= k).mean()),
            "k": k,
        })
    return pd.DataFrame(rows).sort_values("mean_rank").reset_index(drop=True)


def topk_share(features, values, k: int = 15) -> pd.DataFrame:
    """Доля клиентов, у которых признак в top-k по |credit|.

    Args:
        features: имена столбцов.
        values (ndarray): кредиты ``(n_clients, n_features)``.
        k (int): размер топа.

    Returns:
        DataFrame: ``feature``, ``n_clients``, ``share``.
    """
    feat = np.asarray(features)
    absv = np.abs(np.asarray(values, dtype=float))
    top = feat[np.argsort(-absv, axis=1)[:, :k]]
    n = top.shape[0]
    uniq, counts = np.unique(top.ravel(), return_counts=True)
    return pd.DataFrame({
        "feature": uniq,
        "n_clients": counts,
        "share": counts / n,
    }).sort_values(["share", "feature"], ascending=[False, True]).reset_index(drop=True)


def overlap_from_matrices(feat_a, val_a, feat_b, val_b, k: int = 15) -> dict:
    """Пересечение top-k и Spearman знаковых кредитов двух методов.

    Args:
        feat_a, feat_b: имена признаков каждого метода.
        val_a, val_b (ndarray): матрицы кредитов.
        k (int): размер топа.

    Returns:
        dict: ``mean_overlap``, ``std_overlap``, ``mean_spearman``, ``n``.
    """
    ia = {f: j for j, f in enumerate(feat_a)}
    ib = {f: j for j, f in enumerate(feat_b)}
    common = [f for f in feat_a if f in ib]
    if len(common) < 5:
        return {"mean_overlap": 0.0, "mean_spearman": None, "n": 0}
    aa = np.abs(val_a)
    bb = np.abs(val_b)
    overlaps = []
    spears = []
    signed_a = np.asarray(val_a, dtype=float)
    signed_b = np.asarray(val_b, dtype=float)
    idx_a = [ia[f] for f in common]
    idx_b = [ib[f] for f in common]
    for i in range(aa.shape[0]):
        top_a = set(np.asarray(feat_a)[np.argsort(-aa[i])[:k]])
        top_b = set(np.asarray(feat_b)[np.argsort(-bb[i])[:k]])
        overlaps.append(len(top_a & top_b))
        xa, xb = signed_a[i, idx_a], signed_b[i, idx_b]
        if np.std(xa) > 0 and np.std(xb) > 0:
            spears.append(pd.Series(xa).corr(pd.Series(xb), method="spearman"))
    spears = [s for s in spears if pd.notna(s)]
    return {
        "mean_overlap": float(np.mean(overlaps)),
        "std_overlap": float(np.std(overlaps)),
        "mean_spearman": float(np.mean(spears)) if spears else None,
        "n": int(aa.shape[0]),
    }


def treeshap_matrix(stacking: StackingResult, X: pd.DataFrame, indices) -> Tuple[List[str], np.ndarray]:
    """TreeSHAP модуля × вес меты. Не conservation-safe, не основной отчёт.

    Args:
        stacking (StackingResult): обученный стекинг.
        X (DataFrame): клиенты (нужны колонки доменов и меты).
        indices: индексы строк ``X``.

    Returns:
        features, mat: список имён и ndarray ``(n_clients, n_features)``.
    """
    idx = np.asarray(indices)
    meta_c = stacking.meta_booster.predict(
        xgb.DMatrix(X.iloc[idx][stacking.meta_features]), pred_contribs=True,
    )
    acc: Dict[str, np.ndarray] = {}
    for spec in stacking.specs:
        col = score_name(spec.domain)
        w_idx = stacking.meta_features.index(col)
        w = meta_c[:, w_idx]
        dcontrib = spec.booster.predict(
            xgb.DMatrix(X.iloc[idx][spec.features]), pred_contribs=True,
        )
        denom = dcontrib[:, :-1].sum(axis=1)
        denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        scaled = dcontrib[:, :-1] * (w / denom)[:, None]
        for j, feat in enumerate(spec.features):
            vec = scaled[:, j]
            if feat not in acc:
                acc[feat] = vec
            else:
                acc[feat] = np.where(np.abs(vec) >= np.abs(acc[feat]), vec, acc[feat])
    features = list(acc)
    mat = np.stack([acc[f] for f in features], axis=1)
    return features, mat


def treeshap_domain_contribs(stacking: StackingResult, X: pd.DataFrame, idx: int) -> pd.DataFrame:
    """Heuristic TreeSHAP×meta одного клиента (не основной отчёт).

    Args:
        stacking (StackingResult): обученный стекинг.
        X (DataFrame): клиенты.
        idx (int): индекс строки.

    Returns:
        DataFrame: ``feature``, ``domain``, ``treeshap_logit``,
        ``meta_weight``, ``credit_heuristic``, ``abs_credit``.
    """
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
    """Recall по всем драйверам, источникам и стокам.

    Args:
        ranking (DataFrame): рейтинг с колонкой ``feature``.
        k (int): размер топа.

    Returns:
        dict: ``all_precision``, ``all_recall``, ``all_median_rank``,
        ``source_recall``, ``sink_recall``, ``hits``.
    """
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
    """Overlap/Jaccard top-k и Spearman двух таблиц рейтинга.

    Args:
        a, b (DataFrame): рейтинги с ``feature`` и signed-кредитом.
        k (int): размер топа.

    Returns:
        dict: ``overlap``, ``jaccard``, ``spearman``.
    """
    fa = list(dict.fromkeys(a.drop_duplicates("feature")["feature"].tolist()))
    fb = list(dict.fromkeys(b.drop_duplicates("feature")["feature"].tolist()))
    top_a, top_b = set(fa[:k]), set(fb[:k])

    def signed(df: pd.DataFrame) -> pd.DataFrame:
        """Одна строка на признак и signed-кредит (не |credit|)."""
        out = df.drop_duplicates("feature")
        if "credit_to_score" in out.columns:
            col = "credit_to_score"
        elif "credit" in out.columns:
            col = "credit"
        else:
            col = "abs_credit"
        return out[["feature", col]].rename(columns={col: "credit"})

    m2 = signed(a).merge(signed(b), on="feature", suffixes=("_a", "_b"))
    spear = None
    if len(m2) > 5:
        spear = float(m2["credit_a"].corr(m2["credit_b"], method="spearman"))
    return {
        "overlap": len(top_a & top_b),
        "jaccard": len(top_a & top_b) / max(len(top_a | top_b), 1),
        "spearman": spear,
    }


def stacking_predict_fn(stacking: StackingResult, feature_names: List[str]):
    """Замыкание P(NPL)=meta(score_*(x), zone) для KernelSHAP.

    Args:
        stacking (StackingResult): обученный стекинг.
        feature_names (list of str): порядок сырых колонок.

    Returns:
        callable: ``f(X) -> ndarray`` вероятностей NPL.
    """
    def f(X):
        """P(NPL) по сырым фичам: доменные бустеры → мета. Для KernelSHAP."""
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


def kernelshap_matrix(stacking: StackingResult, bg: pd.DataFrame, fg: pd.DataFrame,
                        feature_names: List[str], nsamples: int = 2048, silent: bool = False):
    """Independent KernelSHAP по P(NPL): имена, матрица, meta.

    Args:
        stacking (StackingResult): обученный стекинг.
        bg, fg (DataFrame): фон и факт.
        feature_names (list of str): сырые L1-колонки.
        nsamples (int): число коалиций shap.KernelExplainer.
        silent (bool): приглушить прогресс shap.

    Returns:
        names, sv, meta: список имён, матрица кредитов, словарь зазоров.
    """
    import shap

    np.random.seed(7)
    f = stacking_predict_fn(stacking, feature_names)
    bg_x = bg[feature_names]
    fg_x = fg[feature_names]
    explainer = shap.KernelExplainer(f, bg_x, link="identity")
    sv = explainer.shap_values(
        fg_x,
        nsamples=nsamples,
        l1_reg=f"num_features({len(feature_names)})",
        silent=silent,
    )
    if hasattr(sv, "values"):
        sv = sv.values
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    preds = np.asarray(f(fg_x)).ravel()
    gaps = sv.sum(axis=1) + expected - preds
    meta = {
        "expected_value": expected,
        "nsamples": nsamples,
        "max_conservation_gap": float(np.max(np.abs(gaps))),
        "mean_conservation_gap": float(np.mean(np.abs(gaps))),
    }
    return feature_names, sv, meta


def kernelshap_rankings(stacking: StackingResult, bg: pd.DataFrame, fg: pd.DataFrame,
                        feature_names: List[str], nsamples: int = 2048) -> Tuple[List[pd.DataFrame], dict]:
    """KernelSHAP → список таблиц рейтинга и meta.

    Args:
        stacking, bg, fg, feature_names, nsamples: как у ``kernelshap_matrix``.

    Returns:
        tables, meta: список DataFrame (один на клиента) и словарь shap.
    """
    names, sv, meta = kernelshap_matrix(stacking, bg, fg, feature_names, nsamples=nsamples)
    tables = []
    for i in range(sv.shape[0]):
        tables.append(pd.DataFrame({
            "feature": names,
            "credit": sv[i],
            "abs_credit": np.abs(sv[i]),
        }).sort_values("abs_credit", ascending=False).reset_index(drop=True))
    return tables, meta


def print_recovery(name, features, values, k=15):
    # type: (str, List[str], Any, int) -> pd.DataFrame
    """Напечатать среднее recall@k и sink-recall по матрице кредитов.

    Args:
        name (str): подпись метода (SF, ASV, TreeSHAP, KernelSHAP).
        features (list of str): имена столбцов матрицы ``values``.
        values (ndarray): кредиты shape (n_clients, n_features).
        k (int): порог recovery (по умолчанию 15 драйверов).

    Returns:
        DataFrame: построчный recovery (одна строка на клиента).
    """
    df = recovery_from_matrix(features, values, k=k)
    print(
        name,
        "mean recall@{0}".format(k), round(float(df.recall.mean()), 3),
        "sink_recall", round(float(df.sink_recall.mean()), 3),
        "top1", df.top1.iloc[0],
    )
    return df


show_rec = print_recovery  # имя из старого ноутбука e2e


def domain_auc_table(stacking):
    # type: (StackingResult) -> pd.DataFrame
    """OOF AUC доменов и меты плюс число фичей/драйверов.

    Args:
        stacking (StackingResult): результат ``fit_stacking``.

    Returns:
        DataFrame: ``domain``, ``n_features``, ``n_drivers``, ``auc``.
    """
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
