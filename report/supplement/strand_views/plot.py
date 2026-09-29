"""Supplement Fig S5: every evaluation window pairs each base with its own kinetics, in both strand views.

The polymerase's dwell time depends on the bases it has just passed and the one it is adding, so in a correctly
built row the IPD at a position is explained by the bases at offsets -4 .. +1 and not by those further
downstream, in the forward view and in the reverse view alike. Colour and y axis: the share of the variance of
log IPD explained by the identity of one base (eta squared of a one-way ANOVA over the four bases). Rows without
a modification signal only: the unmethylated library (5mC), the negative class (m6A), the pretraining corpus.

(a) 5mC windows: variance of the IPD at each window position explained by the base at each position. Old store,
    reverse view (kinetics mirrored inside the window: the dependence lies on the anti-diagonal); corrected
    store, forward and reverse view. Dashed: the band of offsets -4 .. +1. Grey rows: the CpG, not an IPD
    position of the statistic; its two base positions are constant.
(b) m6A windows, forward view (T in the read) and reverse view (A in the read). Grey row: the site.
(c) The same dependence against the offset of the base, pooled over positions: 5mC windows, m6A windows, and
    the pretraining corpus. Solid: the stores in use; dashed: the old build (5mC reverse view, both views of
    the old corpus).

Every number drawn is computed by the two anchors; this script only draws.
Sources: analysis/5mc_strand_view_alignment/stats.json, analysis/m6a_strand_view_alignment/stats.json.
Outputs land beside this script.

  python report/supplement/strand_views/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
C5 = json.loads((ROOT / "analysis/5mc_strand_view_alignment/stats.json").read_text())
M6 = json.loads((ROOT / "analysis/m6a_strand_view_alignment/stats.json").read_text())
M6_VIEWS = {"forward view": "strand 0 (T in the read, forward pass)", "reverse view": "strand 1 (A in the read, reverse pass)"}
VIEW_COLORS = {"forward view": "#33302e", "reverse view": "#2a9d8f"}
STORE_DASH = {"current": [1, 0], "old": [5, 3]}  # solid = the store in use, dashed = the old build (caption)
HEAT = ["#ffffff", "#104281"]
SIDE = 210

# ---------------------------------------------------------------- data
def cells(matrix, panel):
    return [{"panel": panel, "k": k, "kp": kp, "eta2": v} for k, row in enumerate(matrix) for kp, v in enumerate(row)]


def profile(by_offset, facet, view, store):
    return [{"facet": facet, "view": view, "store": store, "line": f"{store} {view}", "d": int(d), "eta2": v} for d, v in by_offset.items()]


heat_5mc = pl.DataFrame([c for panel, key in (("old store, reverse view", "old store, reverse view"),
                                              ("corrected store, forward view", "corrected store, forward view"),
                                              ("corrected store, reverse view", "corrected store, reverse view"))
                         for c in cells(C5["eta2_matrix"][key], panel)])
heat_m6a = pl.DataFrame([c for view, key in M6_VIEWS.items() for c in cells(M6["eta2_matrix"][key], view)])
windows_5mc, corpus = C5["tests"]["T2 offset profile, CpG windows"]["by_view"], C5["tests"]["T2 offset profile, pretraining segments"]["by_view"]
windows_m6a = M6["tests"]["T2 offset profile"]["by_view"]
profiles = pl.DataFrame(
    [p for view in VIEW_COLORS for p in profile(windows_5mc[f"corrected store, {view}"]["ipd_eta2_by_offset"], "5mC windows", view, "current")]
    + profile(windows_5mc["old store, reverse view"]["ipd_eta2_by_offset"], "5mC windows", "reverse view", "old")
    + [p for view, key in M6_VIEWS.items() for p in profile(windows_m6a[key]["ipd_eta2_by_offset"], "m6A windows", view, "current")]
    + [p for store, name in (("old", "old"), ("current", "corrected")) for view in VIEW_COLORS
       for p in profile(corpus[f"{name} store, {view}"]["ipd_eta2_by_offset"], "pretraining corpus", view, store)])

# ---------------------------------------------------------------- panels
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)


def heatmap(d, size, vmax, first):
    d = d.with_columns((pl.col("kp") - 0.5).alias("x0"), (pl.col("kp") + 0.5).alias("x1"), (pl.col("k") - 0.5).alias("y0"), (pl.col("k") + 0.5).alias("y1"))
    ticks = list(range(0, size, 5))
    x = alt.X("x0:Q").scale(domain=[-0.5, size - 0.5], nice=False).axis(values=ticks, grid=False).title("base position in the window")
    y = alt.Y("y0:Q").scale(domain=[-0.5, size - 0.5], nice=False).axis(values=ticks, grid=False).title("IPD position in the window" if first else None)
    drawn = alt.Chart(d.filter(pl.col("eta2").is_not_null())).mark_rect().encode(
        x, alt.X2("x1:Q"), y, alt.Y2("y1:Q"), alt.Color("eta2:Q").scale(domain=[0, vmax], range=HEAT, interpolate="rgb", clamp=True).title("variance explained"))
    excluded = alt.Chart(d.filter(pl.col("eta2").is_null())).mark_rect(color="#dcdcdc").encode(x, alt.X2("x1:Q"), y, alt.Y2("y1:Q"))
    band = pl.DataFrame([{"edge": e, "x": kp, "y": kp + shift} for e, shift in (("-4", 4), ("+1", -1)) for kp in (-0.5, size - 0.5)])
    edges = alt.Chart(band).mark_line(strokeDash=[4, 3], strokeWidth=0.8, color="#52514e", clip=True).encode(alt.X("x:Q"), alt.Y("y:Q"), alt.Detail("edge:N"))
    return alt.layer(drawn, excluded, edges).properties(width=SIDE, height=SIDE)


def heat_row(d, size):
    vmax = round(float(d["eta2"].quantile(0.99)), 3)
    panels = list(d["panel"].unique(maintain_order=True))
    return alt.hconcat(*[heatmap(d.filter(pl.col("panel") == p), size, vmax, i == 0).properties(title=alt.TitleParams(p, fontWeight="normal"))
                         for i, p in enumerate(panels)], spacing=24)


def offsets(facet, first):
    d = profiles.filter(pl.col("facet") == facet)
    y = alt.Y("eta2:Q").scale(domain=[0, float(profiles["eta2"].max()) * 1.05]).title("variance explained" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
        alt.X("d:Q").axis(values=list(range(-4, 5)), format="d").title("offset of the base from the IPD position"), y,
        alt.Color("view:N").scale(domain=list(VIEW_COLORS), range=list(VIEW_COLORS.values())).title(None),
        alt.StrokeDash("store:N").scale(domain=list(STORE_DASH), range=list(STORE_DASH.values())).legend(None),
        alt.Detail("line:N"))
    return lines.properties(width=SIDE, height=190, title=alt.TitleParams(facet, fontWeight="normal"))


row_a = heat_row(heat_5mc, 32).properties(title=letter("a"))
row_b = heat_row(heat_m6a, 15).properties(title=letter("b"))
row_c = alt.hconcat(*[offsets(f, i == 0) for i, f in enumerate(["5mC windows", "m6A windows", "pretraining corpus"])], spacing=24).properties(title=letter("c"))
chart = (
    alt.vconcat(row_a, row_b, row_c, spacing=28)
    .resolve_scale(color="independent", strokeDash="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s5_strand_views.svg"))
chart.save(str(OUT / "s5_strand_views.png"), ppi=300)
print(f"wrote {OUT}/s5_strand_views.svg/.png")
