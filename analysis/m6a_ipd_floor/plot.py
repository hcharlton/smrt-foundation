"""No-model single-position IPD floor for the m6A benchmark.

The same experiment as analysis/5mc_ipd_floor on the m6A data: per window
position, rank full val3 rows by the raw 0-255 codec IPD (kin1) straight
from the shards (no model, no fit; normalization is online and monotone,
so ranking is invariant), labels = pos vs neg leaf. The headline floor is
the BEST single position (argmax of the per-position AUPR scan, the
benchmark's pre-registered metric); the center-T value is reported
alongside. The argmax is a 32-way selection on 9.1M rows, so selection
noise is negligible; the floor reads as "the best any one raw IPD value
can do".

m6A specifics vs the CpG script: pos and neg are leaves of ONE memmap
root; rows are one-per-site (no fwd/rev interleave); center_index comes
from the schema (15, the T opposite the m6A adenine); only positions
8-22 carry the 15bp source window - the rest is padding (kin1 = 0 for
every row), so their AUROC is exactly 0.5 and their AUPR the positive
rate. Both AUROC and AUPR are computed exactly from per-class codec
histograms (Mann-Whitney / descending threshold sweep). Reminder: the
labels are ipdSummary-GMM-derived, so unlike the CpG floor this one is
partly the label generator agreeing with itself.

Outputs (m6a_ipd_floor.svg / .png, stats.json) land beside this script.

  python analysis/m6a_ipd_floor/plot.py
"""

import glob
import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

M6A_ROOT = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap"
SPLIT = "val3"

schema = json.loads((M6A_ROOT / "pos" / SPLIT / "schema.json").read_text())
CONTEXT = schema["context"]
CENTER = schema["center_index"]
WINDOW = range(schema["window_offset"],
               schema["window_offset"] + schema["window"])


def leaf_hists(leaf):
    """Codec histograms for one class leaf: IPD per position, center PW."""
    ipd = np.zeros((CONTEXT, 256), dtype=np.int64)
    pw = np.zeros(256, dtype=np.int64)
    offsets = np.arange(CONTEXT) * 256
    n = 0
    paths = sorted(glob.glob(str(M6A_ROOT / leaf / SPLIT / "shard_*.npy")))
    for path in paths:
        arr = np.load(path, mmap_mode="r")
        k = np.asarray(arr[:, :, 1], dtype=np.int64)
        assert k.min() >= 0 and k.max() <= 255
        ipd += np.bincount((k + offsets).ravel(),
                           minlength=CONTEXT * 256).reshape(CONTEXT, 256)
        pw += np.bincount(np.asarray(arr[:, CENTER, 2], dtype=np.int64),
                          minlength=256)
        n += len(arr)
    print(f"  {leaf}/{SPLIT}: {len(paths)} shards, {n:,} rows")
    return ipd, pw, n


def auroc(pos_hist, neg_hist):
    """Exact Mann-Whitney AUROC for integer codec scores:
    P(pos > neg) + 0.5 P(pos == neg) from the class histograms."""
    neg_below = np.cumsum(neg_hist) - neg_hist
    return float((pos_hist * (neg_below + 0.5 * neg_hist)).sum()
                 / (pos_hist.sum() * neg_hist.sum()))


def aupr(pos_hist, neg_hist):
    """Exact average precision for integer codec scores: descending
    threshold sweep over codec values (matches sklearn's step AP)."""
    tp = np.cumsum(pos_hist[::-1]).astype(np.float64)
    fp = np.cumsum(neg_hist[::-1]).astype(np.float64)
    d_recall = pos_hist[::-1] / pos_hist.sum()
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    return float((d_recall * prec).sum())


pos_ipd, pos_pw, n_pos = leaf_hists("pos")
neg_ipd, neg_pw, n_neg = leaf_hists("neg")

scan_auroc = [auroc(pos_ipd[p], neg_ipd[p]) for p in range(CONTEXT)]
scan_aupr = [aupr(pos_ipd[p], neg_ipd[p]) for p in range(CONTEXT)]
best = int(np.argmax(scan_aupr))
if best != int(np.argmax(scan_auroc)):
    print(f"note: argmax differs by metric (AUPR idx {best}, "
          f"AUROC idx {int(np.argmax(scan_auroc))})")

print(f"rows: pos {n_pos:,} neg {n_neg:,} (pos rate {n_pos/(n_pos+n_neg):.3f})")
print(f"IPD floor = best single position: idx {best} "
      f"AUPR {scan_aupr[best]:.4f} AUROC {scan_auroc[best]:.4f}")
print(f"center T (idx {CENTER}): AUPR {scan_aupr[CENTER]:.4f} "
      f"AUROC {scan_auroc[CENTER]:.4f}; "
      f"center PW AUROC {auroc(pos_pw, neg_pw):.4f}")

scan = pl.DataFrame({"position": list(range(CONTEXT)), "auroc": scan_auroc})
chance = alt.Chart(pl.DataFrame({"y": [0.5]})).mark_rule(
    strokeDash=[4, 4], color="#9c9c9c").encode(y="y:Q")
line = alt.Chart(scan).mark_line(point=True).encode(
    alt.X("position:Q", title="window position",
          axis=alt.Axis(values=list(range(0, CONTEXT, 4)) + [CENTER])),
    alt.Y("auroc:Q", title="AUROC (val3, raw codec IPD)",
          scale=alt.Scale(zero=False)),
    tooltip=["position", alt.Tooltip("auroc:Q", format=".4f")],
)
t_mark = alt.Chart(scan.filter(pl.col("position") == CENTER)).mark_text(
    dy=-11, fontSize=11, fontWeight="bold").encode(
    x="position:Q", y="auroc:Q", text=alt.value("T"))
best_mark = alt.Chart(scan.filter(pl.col("position") == best)).mark_text(
    dy=11 if best == CENTER else -11, fontSize=9, color="#e45756").encode(
    x="position:Q", y="auroc:Q", text=alt.value("best"))
chart = alt.layer(chance, line, t_mark, best_mark).properties(
    width=360, height=280,
    title=alt.TitleParams(
        "m6A single-position IPD floor, held-out val3",
        subtitle=[f"no-model ranking by one raw IPD value; floor = best "
                  f"position (idx {best}) AUPR {scan_aupr[best]:.4f}",
                  f"positions outside {WINDOW.start}-{WINDOW.stop - 1} are "
                  f"padding; 5mC counterpart: analysis/5mc_ipd_floor"]),
)
for ext in ("svg", "png"):
    chart.save(OUT_DIR / f"m6a_ipd_floor.{ext}")
    print(f"saved m6a_ipd_floor.{ext}")

stats = {
    "split": SPLIT,
    "sources": {"root": str(M6A_ROOT.relative_to(ROOT))},
    "n_pos": n_pos, "n_neg": n_neg, "pos_rate": n_pos / (n_pos + n_neg),
    "center_index": CENTER,
    "window_positions": [WINDOW.start, WINDOW.stop - 1],
    "layout_note": "raw 0-255 codec kin1, one row per site; positions "
                   "outside the source window are padding (kin1 = 0), "
                   "AUROC 0.5 / AUPR = pos rate by construction",
    "floor": {"definition": "best single-position raw codec IPD "
                            "(argmax of the per-position AUPR scan)",
              "position": best, "aupr": scan_aupr[best],
              "auroc": scan_auroc[best]},
    "center_ipd": {"auroc": scan_auroc[CENTER], "aupr": scan_aupr[CENTER]},
    "center_pw": {"auroc": auroc(pos_pw, neg_pw),
                  "aupr": aupr(pos_pw, neg_pw)},
    "per_position_ipd_auroc": scan_auroc,
    "per_position_ipd_aupr": scan_aupr,
}
(OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
print("saved stats.json")
