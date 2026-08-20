#!/usr/bin/env python3
"""Full-graph NPL stacking + Shapley Flow harness.

530 nodes (522 features + 7 domain scores + NPL_5+), nruns=8, n_fg=8.
KernelSHAP is intentionally omitted (too slow on 500+ columns).
"""
from __future__ import annotations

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
    recovery_at_k,
    recovery_multi,
    stability_leaders,
    treeshap_domain_contribs,
)
from npl.catalogs import DRIVERS, all_feature_names, module_features, score_names, target_name  # noqa: E402
from npl.causal import causal_edges, is_dag, reverse_time_violations  # noqa: E402
from npl.flow_utils import (  # noqa: E402
    build_stacking_graph,
    conservation_errors,
    enrich_with_scores,
    explain_stacking,
    path_edges_table,
    sf_ranking_table,
    summarize_stacking_credits,
)
from npl.stacking import fit_stacking  # noqa: E402
from npl.synthetic import generate_dataset  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    smoke = os.environ.get("SMOKE", "0") == "1"
    n = int(os.environ.get("N", "400" if smoke else "3000"))
    seed = int(os.environ.get("SEED", "7"))
    nruns = int(os.environ.get("NRUNS", "1" if smoke else "8"))
    n_fg = int(os.environ.get("N_FG", "2" if smoke else "8"))
    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"=== NPL full SF  N={n} seed={seed} nruns={nruns} n_fg={n_fg} smoke={smoke} ===")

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
    log(f"graph nodes={n_nodes} edges={n_graph_edges}  ({time.time()-t0:.1f}s)")

    rng = np.random.default_rng(seed)
    y = X[target_name()].to_numpy()
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    fg_idx = np.concatenate([
        rng.choice(pos, size=min(n_fg // 2 + n_fg % 2, len(pos)), replace=False),
        rng.choice(neg, size=min(n_fg // 2, len(neg)), replace=False),
    ])[:n_fg]
    drop_cols = [target_name(), "score_meta"]
    feat_cols = [c for c in X.columns if c not in drop_cols]
    bg = X[feat_cols].median(numeric_only=True).to_frame().T
    # median series may miss columns if mixed; rebuild from numeric
    bg = pd.DataFrame([X[feat_cols].median(numeric_only=True).to_dict()])
    fg = X.iloc[fg_idx][feat_cols].reset_index(drop=True)
    log(f"foreground idx={fg_idx.tolist()} pred={stacking.oof_meta[fg_idx].round(3).tolist()} y={y[fg_idx].tolist()}")

    t0 = time.time()
    log("Shapley Flow started...")
    cf = explain_stacking(graph, bg, fg, nruns=nruns, silent=False)
    sf_sec = time.time() - t0
    log(f"Shapley Flow done in {sf_sec:.1f}s")

    cons = conservation_errors(cf, stacking, fg, bg, idx=0)
    log("conservation client0: " + json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in cons.items()}))

    rankings = []
    rec_rows = []
    for i in range(len(fg)):
        rank = sf_ranking_table(cf, stacking, idx=i, include_asv=True)
        rankings.append(rank)
        rec = recovery_at_k(rank, k=15)
        rec["client"] = int(fg_idx[i])
        rec["y"] = int(y[fg_idx[i]])
        rec["pred"] = float(stacking.oof_meta[fg_idx[i]])
        rec_rows.append(rec)
        rank.head(30).to_csv(out_dir / f"ranking_client{i}.csv", index=False)
        log(f"\n--- client {i} id={fg_idx[i]} y={y[fg_idx[i]]} pred={stacking.oof_meta[fg_idx[i]]:.3f} ---")
        log(f"recovery@15 precision={rec['precision']:.3f} recall={rec['recall']:.3f} median_rank={rec['median_rank']:.1f}")
        log(rank.head(12)[["feature", "domain", "credit_to_score", "role", "asv"]].to_string(index=False))
        log("domain credits:")
        log(summarize_stacking_credits(cf, stacking, idx=i).to_string(index=False))

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(out_dir / "recovery.csv", index=False)
    log("\nrecovery over foreground:")
    log(rec_df[["client", "y", "pred", "precision", "recall", "median_rank"]].to_string(index=False))
    log(f"mean precision@15={rec_df.precision.mean():.3f} mean recall@15={rec_df.recall.mean():.3f}")

    stab = stability_leaders(rankings)
    log(f"stability top1 feature: {stab['feature_top1']}")
    log(f"stability top1 domain:  {stab['domain_top1']}")

    paths = path_edges_table(cf, idx=0)
    paths.head(40).to_csv(out_dir / "path_edges_client0.csv", index=False)

    ts = treeshap_domain_contribs(stacking, X, int(fg_idx[0]))
    ts.head(20).to_csv(out_dir / "treeshap_meta_client0.csv", index=False)
    sf0 = rankings[0]
    merged = sf0.merge(ts[["feature", "credit_heuristic"]], on="feature", how="inner")
    if len(merged) > 5:
        spear = merged["credit_to_score"].corr(merged["credit_heuristic"], method="spearman")
        overlap = len(set(sf0.head(15)["feature"]) & set(ts.head(15)["feature"]))
        log(f"SF vs TreeSHAP×meta Spearman={spear:.3f} top15 overlap={overlap}")

    summary = {
        "n": n,
        "seed": seed,
        "nruns": nruns,
        "n_fg": n_fg,
        "n_nodes": n_nodes,
        "n_graph_edges": n_graph_edges,
        "n_features": len(cols),
        "event_rate": meta["event_rate"],
        "auc_meta": stacking.auc_meta,
        "auc_domains": auc_tbl.to_dict(orient="records"),
        "sf_seconds": sf_sec,
        "conservation_client0": cons,
        "recovery_mean_precision": float(rec_df.precision.mean()),
        "recovery_mean_recall": float(rec_df.recall.mean()),
        "stability": stab,
        "drivers": DRIVERS,
        "foreground": rec_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("\nГОТОВО")
    log(json.dumps({k: summary[k] for k in ("n_nodes", "auc_meta", "sf_seconds",
                                            "recovery_mean_precision", "recovery_mean_recall")}, indent=2))


if __name__ == "__main__":
    main()
