"""Budgeted checkpoint selection, pilot at d768 and 1,000 labels: the four rules side by side.

Reads the 15 runs/<series>_r<rep>.json files of run.py (three series, five replicates), ft_metrics.parquet
(the twins' reported val3 scores) and the two cpgv3 curves parquets (the twins' val2 curves).

Per series, in stats.json:
  val3_mean                      mean val3 AUROC over replicates under each rule
  budgeted_minus_reported        per replicate, with mean, sd and the positive count; the cost of the rule
  budgeted_minus_auroc_1m        the same against the AUROC rule on a million rows (the metric held fixed)
  steps                          the selected step per rule and replicate
  twin_check                     max |pilot reported val3 - ft_metrics test_auroc| and max |pilot val2 curve -
                                 twin results.csv| over eval points: the shared-trajectory claim
Lifts: SSL fine-tuned minus from scratch and frozen SSL minus from scratch, paired per replicate, per rule.
Gate (plan ~/.claude/plans/ameliorate-pretraining-budget.md, Phase 0): the batch proceeds when the pretrained
series keep most of the selection gain, mean budgeted minus reported above -0.03.

Figure: top row, one panel per series, val2 AUROC on the million rows (solid) and on the 1,000-row mirror
chunk (dashed) per replicate, a ring at the budgeted step, a dot at the reported step; bottom row, val3
AUROC per replicate under the four rules, the twin's reported value hollow.

Outputs stats.json and 5mc_budgeted_selection_pilot.png / .svg beside this script.
gwf target analysis_5mc_budgeted_selection_pilot_plot.
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("PILOT_OUT_DIR", Path(__file__).resolve().parent))
RUNS = OUT / "runs"
ARCH, SIZE, REPS = "d768_L8", 1000, range(5)
SERIES = {  # name: (experiment, init_name, label, colour) in the report vocabulary
    "stable_random": ("finetune_stable_joint_cpgv3", "random", "from scratch", "#4a3aa7"),
    "stable_ssl": ("finetune_stable_joint_cpgv3", "ssl_58_best", "SSL fine-tuned", "#2a78d6"),
    "frozen_ssl": ("finetune_frozen_full_cpgv3", "ssl_58_best", "frozen SSL", "#eb6834"),
}
CURVES = {"finetune_stable_joint_cpgv3": ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_curves.parquet",
          "finetune_frozen_full_cpgv3": ROOT / "data/02_analysis/finetune_frozen_full_cpgv3_curves.parquet"}
FT_METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
RULES = ["reported", "auroc_1m", "budgeted", "last"]
GATE = -0.03
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.facecolor": "white", "axes.grid": False})

runs = {(s, r): json.loads((RUNS / f"{s}_r{r}.json").read_text()) for s in SERIES for r in REPS}
ft = pl.read_parquet(FT_METRICS).filter((pl.col("arch") == ARCH) & (pl.col("size") == SIZE))
curves = {e: pl.read_parquet(p).filter((pl.col("arch_name") == ARCH) & (pl.col("train_size") == SIZE)) for e, p in CURVES.items()}


def twin(s, r):
    """The main arm's ft_metrics row and val2 curve for this series and replicate."""
    exp, init, _, _ = SERIES[s]
    row = ft.filter((pl.col("experiment") == exp) & (pl.col("init_name") == init) & (pl.col("rep") == r)).row(0, named=True)
    curve = curves[exp].filter((pl.col("init_name") == init) & (pl.col("rep") == r)).sort("step")
    return row, dict(zip(curve["step"].to_list(), curve["val_auroc"].to_list()))


rows = []  # one per series, replicate and rule
stats = {"series": {}, "lifts": {}}
for s in SERIES:
    per_rule = {rule: [] for rule in RULES}
    steps = {rule: [] for rule in RULES}
    val3_diff, curve_diff, step_match = [], [], []
    for r in REPS:
        run = runs[(s, r)]
        row, twin_curve = twin(s, r)
        for rule in RULES:
            v = run["rules"][rule]
            per_rule[rule].append(v["val3_auroc"])
            steps[rule].append(v["step"])
            rows.append({"series": s, "rep": r, "rule": rule, "step": v["step"], "share_of_budget": v["share_of_budget"],
                         "val2_1m_auroc": v["val2_1m_auroc"], "mirror_auroc": v["mirror_auroc"], "val3_auroc": v["val3_auroc"],
                         "twin_val3_auroc": row["test_auroc"], "twin_step": row["step"]})
        val3_diff.append(abs(run["rules"]["reported"]["val3_auroc"] - row["test_auroc"]))
        curve_diff.append(max(abs(p["val2_1m_auroc"] - twin_curve[p["step"]]) for p in run["curve"] if p["step"] in twin_curve))
        step_match.append(run["rules"]["reported"]["step"] == row["step"])
    b_minus_r = np.array(per_rule["budgeted"]) - np.array(per_rule["reported"])
    b_minus_a = np.array(per_rule["budgeted"]) - np.array(per_rule["auroc_1m"])
    stats["series"][s] = {
        "label": SERIES[s][2],
        "val3_mean": {rule: float(np.mean(per_rule[rule])) for rule in RULES},
        "val3": {rule: per_rule[rule] for rule in RULES},
        "steps": steps,
        "budgeted_minus_reported": {"values": b_minus_r.tolist(), "mean": float(b_minus_r.mean()),
                                    "sd": float(b_minus_r.std(ddof=1)), "n_pos": int((b_minus_r > 0).sum())},
        "budgeted_minus_auroc_1m": {"values": b_minus_a.tolist(), "mean": float(b_minus_a.mean()),
                                    "sd": float(b_minus_a.std(ddof=1)), "n_pos": int((b_minus_a > 0).sum())},
        "twin_check": {"max_abs_val3_reported_diff": float(max(val3_diff)), "max_abs_val2_curve_diff": float(max(curve_diff)),
                       "reported_step_matches_twin": int(sum(step_match))},
    }
for a in ("stable_ssl", "frozen_ssl"):
    stats["lifts"][f"{a}_minus_stable_random"] = {
        rule: {"mean": float(np.mean(d := np.array(stats["series"][a]["val3"][rule]) - np.array(stats["series"]["stable_random"]["val3"][rule]))),
               "values": d.tolist(), "n_pos": int((d > 0).sum())}
        for rule in RULES}
pre = [stats["series"][s]["budgeted_minus_reported"]["mean"] for s in ("stable_ssl", "frozen_ssl")]
stats["gate"] = {"rule": f"mean budgeted minus reported above {GATE} for both pretrained series",
                 "stable_ssl": pre[0], "frozen_ssl": pre[1], "proceed": bool(min(pre) > GATE)}
stats["expectations"] = {  # fixed in the plan before the run
    "twin_val3_within_0.005": bool(max(v["twin_check"]["max_abs_val3_reported_diff"] for v in stats["series"].values()) <= 0.005),
    "twin_curve_within_0.005": bool(max(v["twin_check"]["max_abs_val2_curve_diff"] for v in stats["series"].values()) <= 0.005),
    "pretrained_cost_between_0_and_0.06": bool(all(-0.06 <= x <= 0.005 for s in ("stable_ssl", "frozen_ssl")
                                                   for x in stats["series"][s]["budgeted_minus_reported"]["values"])),
    "scratch_within_0.02": bool(all(abs(x) <= 0.02 for x in stats["series"]["stable_random"]["budgeted_minus_reported"]["values"])),
    "budgeted_lift_in_0.080_to_0.127_5_of_5": bool(0.080 <= stats["lifts"]["stable_ssl_minus_stable_random"]["budgeted"]["mean"] <= 0.127
                                                  and stats["lifts"]["stable_ssl_minus_stable_random"]["budgeted"]["n_pos"] == 5),
    "budgeted_step_le_15_in_3_of_5_pretrained": bool(all(sum(st <= 15 for st in stats["series"][s]["steps"]["budgeted"]) >= 3
                                                         for s in ("stable_ssl", "frozen_ssl"))),
}

fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
for col, s in enumerate(SERIES):
    _, _, label, colour = SERIES[s]
    ax = axes[0, col]
    for r in REPS:
        run = runs[(s, r)]
        st = [p["step"] for p in run["curve"]]
        ax.plot(st, [p["val2_1m_auroc"] for p in run["curve"]], color=colour, lw=1, alpha=0.8)
        ax.plot(st, [p["mirror_auroc"] for p in run["curve"]], color=colour, lw=0.8, ls="--", alpha=0.6)
        b, rep_ = run["rules"]["budgeted"], run["rules"]["reported"]
        ax.scatter([b["step"]], [b["mirror_auroc"]], s=40, facecolors="none", edgecolors=colour, linewidths=1.2)
        ax.scatter([rep_["step"]], [rep_["val2_1m_auroc"]], s=12, color=colour)
    ax.set_title(label, loc="left")
    ax.set_xlabel("step"); ax.set_xscale("log")
    ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1, col]
    v = stats["series"][s]
    for r in REPS:
        ax.plot(range(len(RULES)), [v["val3"][rule][r] for rule in RULES], color=colour, lw=0.8, marker="o", ms=4, alpha=0.8)
        ax.scatter([0], [twin(s, r)[0]["test_auroc"]], s=50, facecolors="none", edgecolors="#52514e", linewidths=1)
    ax.set_xticks(range(len(RULES))); ax.set_xticklabels(["reported\nacc, 1M", "AUROC, 1M", "budgeted\nAUROC, 1k", "last step"])
    ax.set_title(f"{label}: budgeted minus reported {v['budgeted_minus_reported']['mean']:+.3f} "
                 f"(sd {v['budgeted_minus_reported']['sd']:.3f}, {v['budgeted_minus_reported']['n_pos']}/5 positive)", loc="left")
    ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("val2 AUROC: 1M rows (solid), 1k mirror chunk (dashed)"); axes[1, 0].set_ylabel("val3 AUROC per replicate (1M balanced rows)")
fig.suptitle(f"5mC d768 at 1,000 labels: the checkpoint four rules select. Top: ring = budgeted step, dot = reported step. "
             f"Bottom: hollow = the reported run's val3 in ft_metrics. Gate {'passes' if stats['gate']['proceed'] else 'fails'}.",
             fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "5mc_budgeted_selection_pilot.png", dpi=200); fig.savefig(OUT / "5mc_budgeted_selection_pilot.svg")

(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(pl.DataFrame(rows).sort("series", "rule", "rep"))
for s, v in stats["series"].items():
    print(f"{v['label']:15s} val3 mean " + "  ".join(f"{rule} {v['val3_mean'][rule]:.4f}" for rule in RULES)
          + f"  | budgeted - reported {v['budgeted_minus_reported']['mean']:+.4f} sd {v['budgeted_minus_reported']['sd']:.4f} "
          f"{v['budgeted_minus_reported']['n_pos']}/5 pos | twin: val3 diff {v['twin_check']['max_abs_val3_reported_diff']:.4f} "
          f"curve diff {v['twin_check']['max_abs_val2_curve_diff']:.4f} step match {v['twin_check']['reported_step_matches_twin']}/5")
for name, lift in stats["lifts"].items():
    print(f"{name}: " + "  ".join(f"{rule} {lift[rule]['mean']:+.4f} ({lift[rule]['n_pos']}/5)" for rule in RULES))
print("gate:", stats["gate"]); print("expectations:", stats["expectations"])
print(f"wrote {OUT}/stats.json and 5mc_budgeted_selection_pilot.png/.svg")
