"""Slide 5.3: the raw kinetics window has no visible class structure.

First two principal components of the 32-base kinetics window (64 features, log1p + z-score),
1,500 random windows per class. The axis titles carry the variance each component explains and
its AUROC when used alone as a score; the title carries the best of the first 10 components.
PCA fit on 200,000 windows per class in analysis/5mc_window_pca (collect.py).
Source: analysis/5mc_window_pca/stats.json.

  python report/slides/5_3_pca/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
STATS = json.loads((ROOT / "analysis/5mc_window_pca/stats.json").read_text())
EVR, AUROC = STATS["explained_variance_ratio"], STATS["pc_auroc"]
CLASSES = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # not series colours: those mean readouts
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

points = pl.DataFrame(STATS["points"])  # already shuffled, so neither class is drawn on top
best = max(range(len(AUROC)), key=AUROC.__getitem__)
print(f"best single PC: PC{best + 1}, AUROC {AUROC[best]:.4f}")

scatter = alt.Chart(points).mark_circle(size=16, opacity=0.45).encode(
    alt.X("pc1:Q").title(f"PC1 ({EVR[0]:.1%} of variance, AUROC {AUROC[0]:.3f})"),
    alt.Y("pc2:Q").title(f"PC2 ({EVR[1]:.1%} of variance, AUROC {AUROC[1]:.3f})"),
    alt.Color("label:N").scale(domain=list(CLASSES), range=list(CLASSES.values())).title(None))

title = f"best of the first {len(AUROC)} components: PC{best + 1}, AUROC {AUROC[best]:.3f} (0.5 = chance)"
chart = (scatter.properties(width=560, height=360, title=alt.TitleParams(title, fontSize=16, fontWeight="normal", anchor="start"))
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolSize=160, symbolOpacity=1)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "pca.svg"))
chart.save(str(OUT / "pca.png"), ppi=300)
print(f"wrote {OUT}/pca.svg/.png")
