"""Supplementary Table 4: the evaluation contract. Three tables: (A) the four
splits, how each was made and what each is allowed to decide; (B) the endpoint
per benchmark with its no-model floor, reference line and label caveat; (C) the
checkpoint-selection rules and their measured cost. Every number is read from a
stats file, a schema file, a config or a collected parquet; the two constants
that are pipeline defaults (val3 evaluation size, the pretraining selection
rule) are named as such.

Sources: split schema.json files (fractions, seed, unit; 5mC from the corrected
store cpg_pos_v3.memmap, same split as v2); analysis/5mc_ipd_floor_v3,
analysis/m6a_ipd_floor, analysis/m6a_pilot_vs_floor, analysis/m6a_label_noise
stats.json; scripts/experiments/finetune_stable_joint_cpgv3/config.yaml (selection
metric, val2 size); data/02_analysis/ft_metrics.parquet (cost of accuracy
selection, the four manuscript arms only);
data/02_analysis/ssl_runs.parquet (cost of top-1 selection: the selected
segment's probe AUROC against the best over every milestone, at the four
decimals the table reports).

  python report/evaluation_contract/make_table.py
"""

import json
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CPG_SCHEMA = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap/train/schema.json"
M6A_SCHEMA = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap/pos/train/schema.json"
FLOOR_5MC = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())
FLOOR_M6A = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())
REF_M6A = json.loads((ROOT / "analysis/m6a_pilot_vs_floor/stats.json").read_text())
NOISE_M6A = json.loads((ROOT / "analysis/m6a_label_noise/stats.json").read_text())["datasets"]["m6a_2_2 (train cell)"]
FT_CONFIG = yaml.safe_load((ROOT / "scripts/experiments/finetune_stable_joint_cpgv3/config.yaml").read_text())
MANUSCRIPT_ARMS = ("finetune_frozen_full_cpgv3", "finetune_stable_joint_cpgv3", "m6a_frozen_full", "m6a_stable_joint")  # the arms the figures draw
FT_METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
SSL_RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
VAL3_EVAL_ROWS = 1_000_000  # scripts/ft_eval.py default --limit: rows in total, class-balanced (500k per class)
SSL_SELECTION = "argmax of val1 linear-probe top-1 accuracy over every 10k-step milestone (auto_best)"

cpg = json.loads(CPG_SCHEMA.read_text())["splits"]
m6a = json.loads(M6A_SCHEMA.read_text())["splits"]
val3_noise = next(r for r in NOISE_M6A["suspect_rates"] if r["split"] == "val3")

# (A) splits
splits = [
    ("train", cpg["train_pct"], m6a["fractions"]["train"], "fine-tune training sets (first-n blocks per class); probe-head fitting", "nothing", "nothing"),
    ("val1", cpg["val1_pct"], m6a["fractions"]["val1"], "linear probe of every pretraining milestone", "the SSL checkpoint (one per architecture, shared by both benchmarks)", "probe curves only"),
    ("val2", cpg["val2_pct"], m6a["fractions"]["val2"], "in-training evaluation of every fine-tune run", "the fine-tune checkpoint within a run; recipes within an experiment", "trajectory figures only"),
    ("val3", cpg["val3_pct"], m6a["fractions"]["val3"], "one scoring pass per finished run", "nothing", "every endpoint in the paper"),
]
A = ["| split | 5mC fraction (by read) | m6A fraction (by fiber) | used for | may select | reported |", "|---|---|---|---|---|---|"]
A += [f"| {s} | {a:.2f} | {b:.2f} | {u} | {sel} | {rep} |" for s, a, b, u, sel, rep in splits]
A.append(f"\nBoth splits are seeded permutations (seed {cpg['seed']} / {m6a['seed']}, schemes `{cpg['scheme']}` / `{m6a['scheme']}`); "
         f"a molecule lands in exactly one split. m6A: {m6a['n_fibers']:,} fibers.")

# (B) endpoints
ref = REF_M6A["reference_cnn"]; fl5 = FLOOR_5MC["floor"]; flm = FLOOR_M6A["floor"]
B = ["| | 5mC | m6A |", "|---|---|---|",
     f"| primary metric | AUROC | AUPR at natural prevalence |",
     f"| evaluation rows | {VAL3_EVAL_ROWS:,} val3 rows, class-balanced ({VAL3_EVAL_ROWS // 2:,} per class; pipeline default) | full val3, {ref['n']:,} rows at {ref['pos_rate']:.3f} positive |",
     f"| why this metric | prevalence-invariant, so commensurable with the full-split floor | AUROC saturates (floor {flm['auroc']:.3f}, reference {ref['auroc']:.3f}); AUPR spans {flm['aupr']:.3f} to {ref['aupr']:.3f} |",
     f"| secondary metric | none in the main text | AUROC |",
     f"| no-model floor | rank val3 by the stored IPD code at the best single window position: position {fl5['position']}, AUROC {fl5['auroc']:.4f} (full val3, {FLOOR_5MC['n_pos']:,} pos / {FLOOR_5MC['n_neg']:,} neg) | same rule: position {flm['position']} (the centre T), AUPR {flm['aupr']:.4f}, AUROC {flm['auroc']:.4f} (full val3, {FLOOR_M6A['n_pos']:,} pos / {FLOOR_M6A['n_neg']:,} neg) |",
     f"| reference line | none | fibertools CNN scored on the same rows: AUPR {ref['aupr']:.4f}, AUROC {ref['auroc']:.4f} |",
     f"| label caveat | sample-level labels (whole library methylated or unmethylated) | GMM-call labels; {val3_noise['suspect_pos_rate']:.1%} of val3 positives fall below the reference CNN's own t95 = {NOISE_M6A['t95']:.4f} |",
     f"| lift definition | paired: same block and seed for both encoders within a replicate; mean, min to max, count of positive pairs; no intervals at n <= 5 | same |"]

# (C) selection rules and their measured cost
ft = pl.read_parquet(FT_METRICS).filter((pl.col("size") == 1000) & pl.col("test_auroc_aurocsel").is_not_null() & pl.col("experiment").is_in(MANUSCRIPT_ARMS))
cost = (ft.with_columns((pl.col("test_auroc_aurocsel") - pl.col("test_auroc")).alias("delta"))
          .group_by("experiment", "init_name").agg(pl.col("delta").mean().alias("mean"), pl.col("delta").max().alias("max"), pl.len().alias("n"))
          .sort("experiment", "init_name"))
probe_cost = []
for (arch,), g in pl.read_parquet(SSL_RUNS).sort("arch_idx", "segment").group_by("arch", maintain_order=True):
    at_sel = float(f'{g.filter(pl.col("selected")).row(0, named=True)["auto_best_auroc"]:.4f}')
    best = float(f'{g["best_auroc"].max():.4f}')  # over every segment of the arch
    probe_cost.append((arch, best - at_sel))
C = ["| stage | rule | split | measured cost of the rule |", "|---|---|---|---|",
     f"| pretraining checkpoint | {SSL_SELECTION} | val1 | best-AUROC milestone exceeds the selected one by " + ", ".join(f"{a} {d:.4f}" for a, d in probe_cost) + " AUROC |",
     f"| fine-tune checkpoint | best val2 `{FT_CONFIG['classifier']['select_metric']}` over the eval schedule ({FT_CONFIG['scaling']['n_evals']} log-spaced points; val2 evaluated on {FT_CONFIG['scaling']['val_limit']:,} balanced rows) | val2 | AUROC-selected sibling minus accuracy-selected, val3 AUROC at n = 1k: " + "; ".join(f"{e}/{i} mean {m:+.4f}, max {x:+.4f} (n {n})" for e, i, m, x, n in cost.rows()) + " |",
     f"| fine-tune recipe (stable arm) | val2 trajectory amplitude and level at n = 5k, rep 0 (analysis/5mc_recipe_grid_selection) | val2 | n/a (val3 never read) |"]

md = ["# Evaluation contract", "", "## A. Splits", "", *A, "", "## B. Endpoints", "", *B, "", "## C. Checkpoint selection", "", *C, "",
      "Sources: split schema.json files; analysis/{5mc_ipd_floor_v3,m6a_ipd_floor,m6a_pilot_vs_floor,m6a_label_noise}/stats.json; "
      "scripts/experiments/finetune_stable_joint_cpgv3/config.yaml; data/02_analysis/ft_metrics.parquet; data/02_analysis/ssl_runs.parquet. "
      f"Constants: val3 evaluation size {VAL3_EVAL_ROWS:,} rows (scripts/ft_eval.py default) and the auto_best rule (scripts/utils/select_best_ssl_checkpoint.py)."]
(OUT / "st4_evaluation_contract.md").write_text("\n".join(md) + "\n")
rows = [{"table": "A", "item": s, "value": f"5mC {a:.2f} / m6A {b:.2f}; {u}; selects {sel}; reports {rep}"} for s, a, b, u, sel, rep in splits]
rows += [{"table": "B", "item": l.split("|")[1].strip(), "value": l.split("|", 2)[2].strip(" |")} for l in B[2:]]
rows += [{"table": "C", "item": l.split("|")[1].strip(), "value": l.split("|", 2)[2].strip(" |")} for l in C[2:]]
pl.DataFrame(rows).write_csv(OUT / "st4_evaluation_contract.csv")
print("\n".join(md))
