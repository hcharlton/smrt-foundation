"""No-model single-position IPD floor for the CpG (5mC) benchmark, on the
corrected store cpg_{pos,neg}_v3.memmap (docs/indexing_bug_v3.md defect A:
the v2 reverse-view rows carried mirrored kinetics). Same computation as
analysis/5mc_ipd_floor on the same rows; the per-parity split differs
because the odd rows are now correctly indexed. The report figures on the
v3 arms read this folder's stats.json.

The m6A figures all carry a no-model IPD floor (rank rows by the raw
codec IPD at one window position, no fit); this is the CpG counterpart
so both benchmarks anchor to the same kind of bar (analysis/m6a_ipd_floor
is the same experiment on the m6A data). Raw 0-255 codec kin1 straight
from the shards (normalization is online and monotone, so ranking is
invariant), labels = which memmap root a row lives in, full val3.

The headline floor is the BEST single position (argmax of the
32-position AUROC scan); the center-C value is reported alongside. The
argmax is a 32-way selection on 42.9M rows, so selection noise is
negligible; the floor reads as "the best any one raw IPD value can do".

CpG specifics: pos and neg are separate memmap roots; the schema has no
center_index - the methylated C sits at (context - 2) // 2 = 15, the G
at 16. Rows come in interleaved pairs per site (even = fwd view, kin1 =
fi; odd = rev view, kin1 = ri) and the classifier consumes exactly this
mixed row population, so the floor mixes parities too; the per-parity
split is in stats.json. AUROC is prevalence-invariant, so the
full-split floor is commensurable with the balanced fteval endpoint
AUROCs. Unlike m6A (GMM/ipdRatio-derived labels), the CpG labels are
read-level (methylated vs unmethylated BAM), so there is no label
circularity in this floor.

Codec values are integers 0-255, so every AUROC here is computed
exactly from per-class histograms (Mann-Whitney with the tie term)
instead of materializing 42.9M-row score vectors.

Outputs (5mc_ipd_floor_v3.svg / .png, stats.json) land beside this script.

  python analysis/5mc_ipd_floor_v3/plot.py
"""

import glob
import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

POS_ROOT = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap"
NEG_ROOT = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap"
SPLIT = "val3"
CONTEXT = 32
CENTER = 15  # the CpG C: (context - 2) // 2; index 16 is the G


def leaf_hists(root):
    """Codec histograms for one class leaf: IPD per position, center PW,
    center IPD by row parity (even = fwd view, odd = rev view)."""
    ipd = np.zeros((CONTEXT, 256), dtype=np.int64)
    pw = np.zeros(256, dtype=np.int64)
    par = np.zeros((2, 256), dtype=np.int64)
    offsets = np.arange(CONTEXT) * 256
    n = 0
    for path in sorted(glob.glob(str(root / SPLIT / "shard_*.npy"))):
        arr = np.load(path, mmap_mode="r")
        k = np.asarray(arr[:, :, 1], dtype=np.int64)
        assert k.min() >= 0 and k.max() <= 255 and len(arr) % 2 == 0
        ipd += np.bincount((k + offsets).ravel(),
                           minlength=CONTEXT * 256).reshape(CONTEXT, 256)
        pw += np.bincount(np.asarray(arr[:, CENTER, 2], dtype=np.int64),
                          minlength=256)
        for p in (0, 1):
            par[p] += np.bincount(k[p::2, CENTER], minlength=256)
        n += len(arr)
        print(f"  {Path(path).name}: {len(arr):,} rows")
    return ipd, pw, par, n


def auroc(pos_hist, neg_hist):
    """Exact Mann-Whitney AUROC for integer codec scores:
    P(pos > neg) + 0.5 P(pos == neg) from the class histograms."""
    neg_below = np.cumsum(neg_hist) - neg_hist
    return float((pos_hist * (neg_below + 0.5 * neg_hist)).sum()
                 / (pos_hist.sum() * neg_hist.sum()))


print(f"pos leaf {POS_ROOT.name}/{SPLIT}")
pos_ipd, pos_pw, pos_par, n_pos = leaf_hists(POS_ROOT)
print(f"neg leaf {NEG_ROOT.name}/{SPLIT}")
neg_ipd, neg_pw, neg_par, n_neg = leaf_hists(NEG_ROOT)

per_position = [auroc(pos_ipd[p], neg_ipd[p]) for p in range(CONTEXT)]
best = int(np.argmax(per_position))
floor = per_position[best]
fwd = auroc(pos_par[0], neg_par[0])
rev = auroc(pos_par[1], neg_par[1])
pw_floor = auroc(pos_pw, neg_pw)

print(f"rows: pos {n_pos:,} neg {n_neg:,} (pos rate {n_pos/(n_pos+n_neg):.3f})")
print(f"IPD floor = best single position: idx {best} AUROC {floor:.4f}")
print(f"center C (idx {CENTER}): AUROC {per_position[CENTER]:.4f} "
      f"(fwd rows {fwd:.4f}, rev rows {rev:.4f}); center PW {pw_floor:.4f}")

scan = pl.DataFrame({"position": list(range(CONTEXT)), "auroc": per_position})
chance = alt.Chart(pl.DataFrame({"y": [0.5]})).mark_rule(
    strokeDash=[4, 4], color="#9c9c9c").encode(y="y:Q")
line = alt.Chart(scan).mark_line(point=True).encode(
    alt.X("position:Q", title="window position",
          axis=alt.Axis(values=list(range(0, CONTEXT, 4)) + [CENTER])),
    alt.Y("auroc:Q", title="AUROC (val3, raw codec IPD)",
          scale=alt.Scale(zero=False)),
    tooltip=["position", alt.Tooltip("auroc:Q", format=".4f")],
)
cg = alt.Chart(scan.filter(pl.col("position").is_in([CENTER, CENTER + 1]))
               .with_columns(pl.Series("base", ["C", "G"]))).mark_text(
    dy=-11, fontSize=11, fontWeight="bold").encode(
    x="position:Q", y="auroc:Q", text="base:N")
best_mark = alt.Chart(scan.filter(pl.col("position") == best)).mark_text(
    dy=-11, fontSize=9, color="#e45756").encode(
    x="position:Q", y="auroc:Q", text=alt.value("best"))
chart = alt.layer(chance, line, cg, best_mark).properties(
    width=360, height=280,
    title=alt.TitleParams(
        "CpG single-position IPD floor, held-out val3 (v3 store)",
        subtitle=[f"no-model ranking by one raw IPD value; floor = best "
                  f"position (idx {best}) {floor:.4f}",
                  f"center C {per_position[CENTER]:.4f}; m6A counterpart "
                  f"floor: analysis/m6a_ipd_floor"]),
)
for ext in ("svg", "png"):
    chart.save(OUT_DIR / f"5mc_ipd_floor_v3.{ext}")
    print(f"saved 5mc_ipd_floor_v3.{ext}")

stats = {
    "split": SPLIT,
    "sources": {"pos": str(POS_ROOT.relative_to(ROOT)),
                "neg": str(NEG_ROOT.relative_to(ROOT))},
    "n_pos": n_pos, "n_neg": n_neg, "pos_rate": n_pos / (n_pos + n_neg),
    "center_index": CENTER,
    "layout_note": "raw 0-255 codec kin1; rows interleaved per site "
                   "(even = fwd/fi, odd = rev/ri), floor mixes both "
                   "like the classifier row population",
    "floor": {"definition": "best single-position raw codec IPD "
                            "(argmax of the 32-position AUROC scan)",
              "position": best, "auroc": floor},
    "center_ipd": {"auroc": per_position[CENTER],
                   "fwd_rows": fwd, "rev_rows": rev},
    "center_pw": {"auroc": pw_floor},
    "per_position_ipd_auroc": per_position,
}
(OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
print("saved stats.json")
