"""Are the assumptions behind supplement S7 (report/supplement/aggregation_theory)
met on the 5mC val3 prediction dumps? One number per assumption per cell.

(1) Binormal, equal variance: per-class logit moments, sd ratio, the AUROC the
    binormal fit implies vs the empirical (rank) AUROC, and the ROC at three
    false-positive rates, empirical vs binormal.
(2a) Independence of the two strand views of one molecule: the views of a site
    are adjacent dump rows (reverse complements); Pearson correlation of their
    logits within class, the AUROC of the two-view mean, and the k it is worth
    under the independent model, (Phi_inv(AUROC_pair) / Phi_inv(AUROC_1))^2.
(2b) Independence of reads at one site, proxied by shared sequence context:
    within-class intraclass correlation (one-way ANOVA ICC) of the logit
    grouped by the central 6-mer and 8-mer around the CpG; the equicorrelated
    site-level AUROC_k = Phi(Phi_inv(AUROC_1) / sqrt(rho + (1 - rho) / k)) and
    its ceiling at k -> infinity. A true site shares the whole 32-mer, so rho
    from a short context is a lower bound on the shared component.
(3) One state per site on the benchmark: upper bound on the unmethylated
    fraction of the positive library, min over thresholds t of
    P_pos(logit < t) / P_neg(logit < t), which treats the negative library as
    pure and the methylated component as never scoring below t.
(4) What AUROC_1 is: the dump's balance and its rank AUROC (200k rows) next to
    the fteval endpoint (1M rows).

Reads the rep-0 val3 dumps of the four S7 cells through pred_metrics.parquet.
Writes stats.json beside this script. Read-only, seconds.

  python analysis/5mc_aggregation_assumptions/check.py
"""

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
FT_METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
CELLS = {
    "d128, frozen SSL, 1k labels": ("finetune_frozen_full", "ssl_58_best", "d128_L4", 1000),
    "d768, frozen SSL, 1k labels": ("finetune_frozen_full", "ssl_58_best", "d768_L8", 1000),
    "d768, SSL fine-tuned, 10k labels": ("finetune_stable_joint", "ssl_58_best", "d768_L8", 10000),
    "d768, SSL fine-tuned, 8M labels": ("finetune_stable_joint", "ssl_58_best", "d768_L8", 8000000),
}
FPRS = (0.05, 0.1, 0.2)
CONTEXT_HALF = {"6-mer": 2, "8-mer": 3}  # bases each side of the CpG at positions 15, 16
KS = (2, 8, 16, 32)
Phi, Phi_inv = NormalDist().cdf, NormalDist().inv_cdf


def rank_auroc(pos, neg):
    s = np.concatenate([pos, neg]); order = s.argsort(kind="mergesort"); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def moments(x):
    m, s = x.mean(), x.std(ddof=1); z = (x - m) / s
    return {"mean": float(m), "sd": float(s), "skew": float((z ** 3).mean()), "excess_kurtosis": float((z ** 4).mean() - 3)}


def icc_oneway(values, groups):
    """ICC(1) from a one-way random-effects ANOVA on unbalanced groups."""
    g, inv = np.unique(groups, return_inverse=True)
    n_g = np.bincount(inv); N, G = len(values), len(g)
    means = np.bincount(inv, weights=values) / n_g
    ss_between = float((n_g * (means - values.mean()) ** 2).sum()); ss_within = float(((values - means[inv]) ** 2).sum())
    ms_b, ms_w = ss_between / (G - 1), ss_within / (N - G)
    n0 = (N - (n_g ** 2).sum() / N) / (G - 1)
    return max(0.0, (ms_b - ms_w) / (ms_b + (n0 - 1) * ms_w)), G, float(n_g.mean())


pm = pl.read_parquet(PRED_METRICS); ft = pl.read_parquet(FT_METRICS)
out = {}
for label, (exp, init, arch, size) in CELLS.items():
    sel = (pl.col("experiment") == exp) & (pl.col("init_name") == init) & (pl.col("arch") == arch) & (pl.col("size") == size)
    d = pl.read_parquet(pm.filter(sel & (pl.col("rep") == 0)).row(0, named=True)["path"]).sort("label", "shard", "row")
    logit, y = d["logit"].to_numpy().astype(float), d["label"].to_numpy()
    seq = np.array(d["seq"].to_list()).astype(int)
    pos, neg = logit[y == 1], logit[y == 0]
    auroc_1 = rank_auroc(pos, neg)
    mp, mn = moments(pos), moments(neg)
    dmu, s0, s1 = mp["mean"] - mn["mean"], mn["sd"], mp["sd"]
    roc = []
    for fpr in FPRS:
        t = np.quantile(neg, 1 - fpr)
        t_b = mn["mean"] + s0 * Phi_inv(1 - fpr)
        roc.append({"fpr": fpr, "tpr_empirical": float((pos > t).mean()), "tpr_binormal": 1 - Phi((t_b - mp["mean"]) / s1)})
    # (2a) two strand views of one site = adjacent rows
    rc = np.vectorize({0: 3, 1: 2, 2: 1, 3: 0, 4: 4}.get)(seq[:, ::-1])
    paired = float((rc[0::2] == seq[1::2]).all(axis=1).mean())
    pair_mean = logit.reshape(-1, 2).mean(axis=1); y_pair = y[0::2]
    corr = {"pos": float(np.corrcoef(pos[0::2], pos[1::2])[0, 1]), "neg": float(np.corrcoef(neg[0::2], neg[1::2])[0, 1])}
    auroc_pair = rank_auroc(pair_mean[y_pair == 1], pair_mean[y_pair == 0])
    # (2b) context ICC within class
    context = {}
    for name, h in CONTEXT_HALF.items():
        key = np.array(["".join(map(str, r)) for r in seq[:, 15 - h: 17 + h]])
        rho_p, g_p, n_p = icc_oneway(pos, key[y == 1]); rho_n, g_n, n_n = icc_oneway(neg, key[y == 0])
        rho = (rho_p + rho_n) / 2
        context[name] = {"icc_pos": rho_p, "icc_neg": rho_n, "rho": rho, "groups_pos": int(g_p), "mean_group_size_pos": n_p,
                         "auroc_k_equicorrelated": {str(k): Phi(Phi_inv(auroc_1) / math.sqrt(rho + (1 - rho) / k)) for k in KS},
                         "auroc_ceiling": Phi(Phi_inv(auroc_1) / math.sqrt(rho)) if rho > 0 else 1.0}
    # (3) purity bound on the positive library
    bound = {}
    for q in (0.01, 0.05, 0.10, 0.25):
        t = np.quantile(neg, q); bound[str(q)] = float((pos < t).mean() / (neg < t).mean())
    # (4) endpoint agreement
    ft_cell = ft.filter(sel)
    out[label] = {
        "cell": [exp, init, arch, size], "rows": {"pos": int(len(pos)), "neg": int(len(neg))},
        "auroc_1_dump_rep0": auroc_1, "auroc_fteval_rep0": float(ft_cell.filter(pl.col("rep") == 0)["test_auroc"][0]),
        "auroc_fteval_mean_over_reps": float(ft_cell["test_auroc"].mean()),
        "shape": {"pos": mp, "neg": mn, "sd_ratio_pos_over_neg": s1 / s0,
                  "auroc_binormal_unequal": Phi(dmu / math.sqrt(s0 ** 2 + s1 ** 2)),
                  "auroc_binormal_equal_pooled": Phi(dmu / (math.sqrt(2) * math.sqrt((s0 ** 2 + s1 ** 2) / 2))), "roc": roc},
        "two_views": {"adjacent_rows_are_reverse_complements": paired, "logit_correlation_within_pair": corr,
                      "auroc_pair_mean": auroc_pair, "auroc_k2_independent": Phi(math.sqrt(2) * Phi_inv(auroc_1)),
                      "effective_k": (Phi_inv(auroc_pair) / Phi_inv(auroc_1)) ** 2},
        "context": context,
        "positive_library_unmethylated_fraction_upper_bound": {"by_neg_quantile": bound, "min": min(bound.values())},
    }
    c = out[label]
    print(f"\n== {label}: AUROC_1 {auroc_1:.4f} (fteval rep0 {c['auroc_fteval_rep0']:.4f})")
    print(f"   shape: sd ratio {s1 / s0:.3f}; skew pos {mp['skew']:+.2f} neg {mn['skew']:+.2f}; kurt pos {mp['excess_kurtosis']:+.2f} neg {mn['excess_kurtosis']:+.2f}; "
          f"binormal AUROC {c['shape']['auroc_binormal_unequal']:.4f}; TPR@FPR " + ", ".join(f"{r['fpr']}: {r['tpr_empirical']:.3f} vs {r['tpr_binormal']:.3f}" for r in roc))
    print(f"   two views: corr pos {corr['pos']:.3f} neg {corr['neg']:.3f}; pair AUROC {auroc_pair:.4f} vs k=2 independent {c['two_views']['auroc_k2_independent']:.4f}; effective k {c['two_views']['effective_k']:.2f}")
    for name, v in context.items():
        print(f"   {name}: ICC pos {v['icc_pos']:.3f} neg {v['icc_neg']:.3f} (groups {v['groups_pos']}, mean size {v['mean_group_size_pos']:.0f}); "
              f"AUROC_k equicorrelated k=8 {v['auroc_k_equicorrelated']['8']:.3f}, 32 {v['auroc_k_equicorrelated']['32']:.3f}; ceiling {v['auroc_ceiling']:.3f}")
    print(f"   positive-library unmethylated fraction <= {c['positive_library_unmethylated_fraction_upper_bound']['min']:.3f}")
(OUT / "stats.json").write_text(json.dumps(out, indent=2))
print(f"\nwrote {OUT}/stats.json")
