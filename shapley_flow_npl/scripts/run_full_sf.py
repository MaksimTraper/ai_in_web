#!/usr/bin/env python3
"""Полный прогон NPL stacking + Shapley Flow.

530 узлов. Сравнивает SF, ASV, KernelSHAP и TreeSHAP×meta на одном
foreground. Env: N, SEED, NRUNS, N_FG, KERNEL_NSAMPLES, SKIP_KERNEL, SMOKE.
"""
from typing import Any, Dict, List, Optional, Set, Tuple
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from npl.audit import (  # noqa: E402
    domain_auc_table,
    driver_rank_stats,
    kernelshap_matrix,
    overlap_from_matrices,
    rank_overlap,
    ranking_from_row,
    recovery_at_k,
    recovery_from_matrix,
    recovery_sources_sinks,
    summarize_recovery,
    topk_share,
    treeshap_domain_contribs,
    treeshap_matrix,
)
from npl.catalogs import DRIVERS, SOURCE_DRIVERS, SINK_DRIVERS, all_feature_names, module_features, score_names, target_name  # noqa: E402
from npl.causal import causal_edges, is_dag, reverse_time_violations  # noqa: E402
from npl.flow_utils import (  # noqa: E402
    asv_credit_matrix,
    asv_ranking_table,
    build_stacking_graph,
    conservation_errors,
    count_sources,
    domain_credit_matrix,
    enrich_with_scores,
    explain_stacking,
    frankenstein_split,
    path_edges_table,
    sf_credit_matrix,
    sf_ranking_table,
    summarize_stacking_credits,
)
from npl.stacking import fit_stacking  # noqa: E402
from npl.synthetic import generate_dataset  # noqa: E402


def log(msg: str) -> None:
    """Печать с flush — прогресс не буферизуется в пайпах."""
    print(msg, flush=True)


def _attach_clients(rec: pd.DataFrame, method: str, fg_idx, y, pred) -> pd.DataFrame:
    """К recovery добавить method, id клиента, y и pred."""
    out = rec.copy()
    out.insert(0, "method", method)
    out.insert(1, "client", np.asarray(fg_idx))
    out.insert(2, "y", np.asarray(y))
    out.insert(3, "pred", np.asarray(pred))
    return out


def _top1_counts(series: pd.Series, n: int) -> Dict[str, int]:
    """Частоты top-1 (для stability в summary.json)."""
    return {str(k): int(v) for k, v in series.value_counts().head(n).items()}


def main() -> None:
    """Синтетика -> стекинг -> граф -> SF/ASV/TreeSHAP/Kernel -> артефакты."""
    smoke = os.environ.get("SMOKE", "0") == "1"
    n = int(os.environ.get("N", "400" if smoke else "3000"))
    seed = int(os.environ.get("SEED", "7"))
    nruns = int(os.environ.get("NRUNS", "1" if smoke else "8"))
    n_fg = int(os.environ.get("N_FG", "2" if smoke else "1000"))
    kernel_ns = int(os.environ.get("KERNEL_NSAMPLES", "256" if smoke else "2048"))
    skip_kernel = os.environ.get("SKIP_KERNEL", "0") == "1"
    save_rankings = int(os.environ.get("SAVE_RANKINGS", "2" if smoke else "8"))
    out_dir = ROOT / "artifacts" / "smoke" if smoke else ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"=== NPL full SF  N={n} seed={seed} nruns={nruns} n_fg={n_fg} "
        f"kernel_ns={kernel_ns} save_rankings={save_rankings} smoke={smoke} ===")

    feats = module_features()
    cols = all_feature_names()
    edges = causal_edges()
    log(f"unique features: {len(cols)}")
    for k, v in feats.items():
        log(f"  {k:22s} {len(v):3d} feats")
    log(f"causal edges: {len(edges)}  DAG={is_dag(edges)}  reverse-time={reverse_time_violations(edges)}")
    if not is_dag(edges):
        raise SystemExit("causal graph is not a DAG")
    if reverse_time_violations(edges):
        raise SystemExit(f"reverse-time edges: {reverse_time_violations(edges)}")

    t0 = time.time()
    raw, meta = generate_dataset(n=n, seed=seed)
    log(f"synthetic: n={meta['n']} event_rate={meta['event_rate']:.3f}  ({time.time()-t0:.1f}s)")
    log(f"drivers: {DRIVERS}")

    t0 = time.time()
    stacking = fit_stacking(raw, n_splits=4, seed=seed)
    log(f"stacking AUC={stacking.auc_meta:.3f}  ({time.time()-t0:.1f}s)")
    auc_tbl = domain_auc_table(stacking)
    log(auc_tbl.to_string(index=False))
    auc_tbl.to_csv(out_dir / "auc_table.csv", index=False)

    X = enrich_with_scores(stacking.X_enriched, stacking)
    score_cols = score_names()
    missing_scores = [c for c in score_cols if c not in X.columns]
    if missing_scores:
        raise SystemExit(f"missing scores: {missing_scores}")

    t0 = time.time()
    graph = build_stacking_graph(X, stacking)
    n_nodes = len(graph.nodes)
    n_graph_edges = sum(len(n.args) for n in graph.nodes)
    log("graph nodes={0} edges={1} sources={2}  ({3:.1f}s)".format(
        n_nodes, n_graph_edges, count_sources(graph), time.time() - t0))

    rng = np.random.default_rng(seed)
    y = X[target_name()].to_numpy()
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = min(n_fg // 2 + n_fg % 2, len(pos))
    n_neg = min(n_fg - n_pos, len(neg))
    fg_idx = np.concatenate([
        rng.choice(pos, size=n_pos, replace=False),
        rng.choice(neg, size=n_neg, replace=False),
    ])
    drop_cols = [target_name(), "score_meta"]
    feat_cols = [c for c in X.columns if c not in drop_cols]
    bg, _ = frankenstein_split(X, 1, drop_cols=drop_cols)
    fg = X.iloc[fg_idx][feat_cols].reset_index(drop=True)
    y_fg = y[fg_idx]
    pred_fg = stacking.oof_meta[fg_idx]
    log(f"foreground n={len(fg_idx)} pos={int(y_fg.sum())} neg={int((y_fg == 0).sum())} "
        f"pred_mean={float(pred_fg.mean()):.3f}")

    t0 = time.time()
    log("Shapley Flow started...")
    cf = explain_stacking(graph, bg, fg, nruns=nruns, silent=False)
    sf_sec = time.time() - t0
    log(f"Shapley Flow done in {sf_sec:.1f}s")

    cons = conservation_errors(cf, stacking, fg, bg, idx=0)
    log("conservation client0: " + json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in cons.items()}))

    n_detail = min(save_rankings, len(fg_idx))
    sf_feat, sf_mat = sf_credit_matrix(cf, stacking, n_fg=len(fg_idx))
    asv_feat, asv_mat = asv_credit_matrix(cf, n_fg=len(fg_idx))
    ts_feat, ts_mat = treeshap_matrix(stacking, X, fg_idx)
    dom_names, dom_mat = domain_credit_matrix(cf, stacking, n_fg=len(fg_idx))
    log(f"matrices: SF {sf_mat.shape} ASV {asv_mat.shape} TreeSHAP {ts_mat.shape}")

    rec_sf = _attach_clients(recovery_from_matrix(sf_feat, sf_mat), "SF", fg_idx, y_fg, pred_fg)
    rec_asv = _attach_clients(recovery_from_matrix(asv_feat, asv_mat), "ASV", fg_idx, y_fg, pred_fg)
    rec_ts = _attach_clients(recovery_from_matrix(ts_feat, ts_mat), "TreeSHAP×meta", fg_idx, y_fg, pred_fg)

    rec_parts = [rec_sf, rec_asv, rec_ts]
    methods = {
        "SF": (sf_feat, sf_mat),
        "ASV": (asv_feat, asv_mat),
        "TreeSHAP×meta": (ts_feat, ts_mat),
    }

    for i in range(n_detail):
        rank = sf_ranking_table(cf, stacking, idx=i, include_asv=True)
        rec = recovery_at_k(rank, k=15)
        rank.to_csv(out_dir / f"ranking_client{i}.csv", index=False)
        asv_ranking_table(cf, idx=i).to_csv(out_dir / f"asv_client{i}.csv", index=False)
        log(f"\n--- client {i} id={fg_idx[i]} y={y_fg[i]} pred={pred_fg[i]:.3f} ---")
        log(f"SF recovery@15 precision={rec['precision']:.3f} recall={rec['recall']:.3f} "
            f"median_rank={rec['median_rank']:.1f}")
        log(rank.head(12)[["feature", "domain", "credit_to_score", "role", "asv"]].to_string(index=False))
        log("domain credits:")
        log(summarize_stacking_credits(cf, stacking, idx=i).to_string(index=False))

    rec_sf[["client", "y", "pred", "precision", "recall", "median_rank"]].to_csv(
        out_dir / "recovery.csv", index=False,
    )
    log("\nSF recovery over foreground:")
    log(f"mean precision@15={rec_sf.precision.mean():.3f} std={rec_sf.precision.std():.3f} "
        f"mean recall@15={rec_sf.recall.mean():.3f} std={rec_sf.recall.std():.3f}")

    domain_top1 = [dom_names[j] for j in np.argmax(np.abs(dom_mat), axis=1)]
    stab = {
        "feature_top1": _top1_counts(rec_sf["top1"], 10),
        "domain_top1": _top1_counts(pd.Series(domain_top1), 10),
    }
    log(f"stability top1 feature: {stab['feature_top1']}")
    log(f"stability top1 domain:  {stab['domain_top1']}")

    paths = path_edges_table(cf, idx=0)
    paths.head(40).to_csv(out_dir / "path_edges_client0.csv", index=False)

    kernel_sec = None
    kernel_meta: dict = {}
    if skip_kernel:
        log("KernelSHAP skipped (SKIP_KERNEL=1)")
    else:
        raw_names = all_feature_names()
        t0 = time.time()
        log(f"KernelSHAP started nsamples={kernel_ns} d={len(raw_names)} n_fg={len(fg)}...")
        k_feat, k_mat, kernel_meta = kernelshap_matrix(
            stacking, bg, fg, raw_names, nsamples=kernel_ns, silent=False,
        )
        kernel_sec = time.time() - t0
        log(f"KernelSHAP done in {kernel_sec:.1f}s  conservation_gap={kernel_meta.get('mean_conservation_gap')}")
        rec_k = _attach_clients(recovery_from_matrix(k_feat, k_mat), "KernelSHAP", fg_idx, y_fg, pred_fg)
        rec_parts.append(rec_k)
        methods["KernelSHAP"] = (k_feat, k_mat)
        for i in range(n_detail):
            ranking_from_row(k_feat, k_mat[i]).to_csv(out_dir / f"kernelshap_client{i}.csv", index=False)

    ts0 = treeshap_domain_contribs(stacking, X, int(fg_idx[0]))
    ts0 = ts0.rename(columns={"credit_heuristic": "credit"})
    ts0.to_csv(out_dir / "treeshap_meta_client0.csv", index=False)
    for i in range(n_detail):
        ranking_from_row(ts_feat, ts_mat[i]).to_csv(out_dir / f"treeshap_client{i}.csv", index=False)

    rec_methods_df = pd.concat(rec_parts, ignore_index=True)
    rec_methods_df.to_csv(out_dir / "recovery_by_method.csv", index=False)
    rec_summary = summarize_recovery(rec_methods_df)
    rec_summary.to_csv(out_dir / "recovery_by_method_summary.csv", index=False)
    rec_by_y = (
        rec_methods_df.groupby(["method", "y"])[["precision", "recall", "source_recall", "sink_recall"]]
        .mean()
        .reset_index()
    )
    rec_by_y.to_csv(out_dir / "recovery_by_method_and_y.csv", index=False)
    log("\nmean recovery by method:")
    log(rec_summary.to_string(index=False))
    log("\nmean recovery by method and y:")
    log(rec_by_y.to_string(index=False))

    driver_rows = []
    top_share_rows = []
    for name, (feat, mat) in methods.items():
        dstat = driver_rank_stats(feat, mat, k=15)
        dstat.insert(0, "method", name)
        driver_rows.append(dstat)
        share = topk_share(feat, mat, k=15).head(25)
        share.insert(0, "method", name)
        top_share_rows.append(share)
    driver_df = pd.concat(driver_rows, ignore_index=True)
    driver_df.to_csv(out_dir / "driver_rank_by_method.csv", index=False)
    pd.concat(top_share_rows, ignore_index=True).to_csv(out_dir / "topk15_share_by_method.csv", index=False)
    log("\ndriver hit@15 / mean rank:")
    pivot_hit = driver_df.pivot(index="feature", columns="method", values="hit_at_k")
    log(pivot_hit.round(3).to_string())

    overlap_rows = []
    names = list(methods)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = overlap_from_matrices(methods[a][0], methods[a][1], methods[b][0], methods[b][1], k=15)
            overlap_rows.append({"a": a, "b": b, **ov})
            log(f"{a} vs {b}: mean overlap@15={ov['mean_overlap']:.2f} "
                f"Spearman={ov['mean_spearman']}")
    ov_df = pd.DataFrame(overlap_rows)
    ov_df.to_csv(out_dir / "method_overlap_mean.csv", index=False)

    def _with_credit(df: pd.DataFrame) -> pd.DataFrame:
        """Нормализовать колонку signed-кредита к имени ``credit``."""
        out = df.copy()
        if "credit" not in out.columns and "credit_to_score" in out.columns:
            out["credit"] = out["credit_to_score"]
        return out

    sf0 = _with_credit(sf_ranking_table(cf, stacking, idx=0, include_asv=True))
    asv0 = asv_ranking_table(cf, idx=0)
    detail0 = {"SF": sf0, "ASV": asv0, "TreeSHAP×meta": ts0}
    if "KernelSHAP" in methods:
        detail0["KernelSHAP"] = ranking_from_row(methods["KernelSHAP"][0], methods["KernelSHAP"][1][0])
    cmp_rows = []
    for name, tbl in detail0.items():
        rec = recovery_at_k(tbl, k=15)
        split = recovery_sources_sinks(tbl, k=15)
        cmp_rows.append({
            "method": name,
            "precision@15": rec["precision"],
            "recall@15": rec["recall"],
            "median_rank": rec["median_rank"],
            "source_recall@15": split["source_recall"],
            "sink_recall@15": split["sink_recall"],
            "top5": ", ".join(list(dict.fromkeys(tbl["feature"].tolist()))[:5]),
        })
    cmp_df = pd.DataFrame(cmp_rows)
    ov0_rows = []
    dnames = list(detail0)
    for i, a in enumerate(dnames):
        for b in dnames[i + 1:]:
            ov = rank_overlap(_with_credit(detail0[a]), _with_credit(detail0[b]), k=15)
            ov0_rows.append({"a": a, "b": b, **ov})
    ov0_df = pd.DataFrame(ov0_rows)
    cmp_df.to_csv(out_dir / "method_recovery_client0.csv", index=False)
    ov0_df.to_csv(out_dir / "method_overlap_client0.csv", index=False)
    log("\nmethod recovery client0:")
    log(cmp_df.to_string(index=False))

    np.savez_compressed(
        out_dir / "credits_fg.npz",
        fg_idx=np.asarray(fg_idx),
        y=np.asarray(y_fg),
        pred=np.asarray(pred_fg),
        sf_features=np.asarray(sf_feat, dtype=object),
        sf=sf_mat,
        asv_features=np.asarray(asv_feat, dtype=object),
        asv=asv_mat,
        treeshap_features=np.asarray(ts_feat, dtype=object),
        treeshap=ts_mat,
        **({
            "kernelshap_features": np.asarray(methods["KernelSHAP"][0], dtype=object),
            "kernelshap": methods["KernelSHAP"][1],
        } if "KernelSHAP" in methods else {}),
    )
    pd.DataFrame({
        "client": fg_idx, "y": y_fg, "pred": pred_fg,
        "sf_top1": rec_sf["top1"].to_numpy(),
        "domain_top1": domain_top1,
    }).to_csv(out_dir / "fg_clients.csv", index=False)

    mean_by_method = {
        m: rec_methods_df.loc[rec_methods_df.method == m, ["precision", "recall", "source_recall", "sink_recall"]]
        .mean().to_dict()
        for m in rec_methods_df.method.unique()
    }
    std_by_method = {
        m: rec_methods_df.loc[rec_methods_df.method == m, ["precision", "recall", "source_recall", "sink_recall"]]
        .std().to_dict()
        for m in rec_methods_df.method.unique()
    }

    summary = {
        "n": n,
        "seed": seed,
        "nruns": nruns,
        "n_fg": int(len(fg_idx)),
        "n_fg_pos": int(y_fg.sum()),
        "n_fg_neg": int((y_fg == 0).sum()),
        "kernel_nsamples": kernel_ns,
        "n_nodes": n_nodes,
        "n_graph_edges": n_graph_edges,
        "n_features": len(cols),
        "event_rate": meta["event_rate"],
        "auc_meta": stacking.auc_meta,
        "auc_domains": auc_tbl.to_dict(orient="records"),
        "sf_seconds": sf_sec,
        "kernelshap_seconds": kernel_sec,
        "kernelshap": kernel_meta,
        "conservation_client0": cons,
        "recovery_mean_precision": float(rec_sf.precision.mean()),
        "recovery_mean_recall": float(rec_sf.recall.mean()),
        "recovery_by_method": mean_by_method,
        "recovery_by_method_std": std_by_method,
        "recovery_summary": rec_summary.to_dict(orient="records"),
        "method_overlap_mean": ov_df.to_dict(orient="records"),
        "method_recovery_client0": cmp_df.to_dict(orient="records"),
        "method_overlap_client0": ov0_df.to_dict(orient="records"),
        "stability": stab,
        "drivers": DRIVERS,
        "source_drivers": list(SOURCE_DRIVERS),
        "sink_drivers": list(SINK_DRIVERS),
        "foreground_head": rec_sf.head(n_detail)[["client", "y", "pred", "precision", "recall", "median_rank"]].to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("\nГОТОВО")
    log(json.dumps({k: summary[k] for k in ("n_nodes", "n_fg", "auc_meta", "sf_seconds",
                                            "kernelshap_seconds",
                                            "recovery_mean_precision", "recovery_mean_recall")}, indent=2))


if __name__ == "__main__":
    main()
