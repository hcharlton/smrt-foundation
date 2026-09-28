"""Slide 5.4: the pretrained readout has class structure the raw window lacks, without ever seeing a label.

The windows drawn on 5_3_pca (same 1,500 per class), now as the 768-d readout of the pretrained d768
encoder (centre latent, what every downstream head reads): first two principal components. The axis
titles carry the variance each component explains and its AUROC when used alone as a score. The title
compares the best of the first 10 components with the raw window and with the same encoder at random
init, all fit on the same 10,000 windows per class in analysis/5mc_latent_pca (collect.py).
Source: analysis/5mc_latent_pca/stats.json.

  python report/slides/5_4_pca_readout/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
STATS = json.loads((ROOT / "analysis/5mc_latent_pca/stats.json").read_text())
READOUT = STATS["encoders"]["ssl_58_best"]["centre"]
EVR, AUROC = READOUT["explained_variance_ratio"], READOUT["pc_auroc"]
RAW, UNTRAINED = max(STATS["raw_window_same_rows"]["pc_auroc"]), max(STATS["encoders"]["random"]["centre"]["pc_auroc"])
CLASSES = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # as 5_3_pca; not series colours
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

points = pl.DataFrame(READOUT["points"])  # the 5_3 points, same shuffled order
best = max(range(len(AUROC)), key=AUROC.__getitem__)
print(f"best single PC: PC{best + 1}, AUROC {AUROC[best]:.4f}; raw window {RAW:.4f}; untrained encoder {UNTRAINED:.4f}")

scatter = alt.Chart(points).mark_circle(size=16, opacity=0.45).encode(
    alt.X("pc1:Q").title(f"PC1 ({EVR[0]:.1%} of variance, AUROC {AUROC[0]:.3f})"),
    alt.Y("pc2:Q").title(f"PC2 ({EVR[1]:.1%} of variance, AUROC {AUROC[1]:.3f})"),
    alt.Color("label:N").scale(domain=list(CLASSES), range=list(CLASSES.values())).title(None))

title = [f"best of the first {len(AUROC)} components: PC{best + 1}, AUROC {AUROC[best]:.3f}",
         f"(raw window {RAW:.3f}, the same encoder untrained {UNTRAINED:.3f})"]
chart = (scatter.properties(width=560, height=360, title=alt.TitleParams(title, fontSize=16, fontWeight="normal", anchor="start"))
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolSize=160, symbolOpacity=1)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "pca_readout.svg"))
chart.save(str(OUT / "pca_readout.png"), ppi=300)
print(f"wrote {OUT}/pca_readout.svg/.png")
