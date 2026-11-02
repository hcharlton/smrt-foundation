"""Supplement Fig S5: every evaluation window pairs each base with its own kinetics, in both strand views. Reads the two
strand-view anchors (eta squared: the share of the variance of log IPD at one window position explained by the base at
another, per view, on rows without a modification signal; and the same pooled by offset) and draws the matrices with the
band of offsets -4 to +1 dashed, then the pooled profile against the offset. In a correctly built row the band carries it."""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
C5 = json.loads((ROOT / "analysis/5mc_strand_view_alignment/stats.json").read_text())
M6 = json.loads((ROOT / "analysis/m6a_strand_view_alignment/stats.json").read_text())
C5_VIEWS = {"forward view": "corrected store, forward view", "reverse view": "corrected store, reverse view"}  # panel: anchor key
M6_VIEWS = {"forward view": "strand 0 (T in the read, forward pass)", "reverse view": "strand 1 (A in the read, reverse pass)"}
SIZE_5MC, SIZE_M6A = 32, 15  # window positions
BAND = (("-4", 4), ("+1", -1))  # the dashed band: offset label, offset of the base from the IPD position

df_heat = pl.DataFrame(  # one cell per (IPD position k, base position kp) of each view of each benchmark; null = the site's own base positions
    [{"windows": "5mC", "panel": view, "k": k, "kp": kp, "eta2": v}
     for view, key in C5_VIEWS.items() for k, row in enumerate(C5["eta2_matrix"][key]) for kp, v in enumerate(row)]
    + [{"windows": "m6A", "panel": view, "k": k, "kp": kp, "eta2": v}
       for view, key in M6_VIEWS.items() for k, row in enumerate(M6["eta2_matrix"][key]) for kp, v in enumerate(row)]
).with_columns((pl.col("kp") - 0.5).alias("x0"), (pl.col("kp") + 0.5).alias("x1"), (pl.col("k") - 0.5).alias("y0"), (pl.col("k") + 0.5).alias("y1"))
df_profiles = pl.DataFrame(
    [{"facet": "5mC windows", "view": view, "d": int(d), "eta2": v} for view, key in C5_VIEWS.items()
     for d, v in C5["tests"]["T2 offset profile, CpG windows"]["by_view"][key]["ipd_eta2_by_offset"].items()]
    + [{"facet": "m6A windows", "view": view, "d": int(d), "eta2": v} for view, key in M6_VIEWS.items()
       for d, v in M6["tests"]["T2 offset profile"]["by_view"][key]["ipd_eta2_by_offset"].items()])
vmax_5mc = round(float(df_heat.filter(pl.col("windows") == "5mC")["eta2"].quantile(0.99)), 3)  # top of the colour ramp per row, clamped above
vmax_m6a = round(float(df_heat.filter(pl.col("windows") == "m6A")["eta2"].quantile(0.99)), 3)
y_max_c = float(df_profiles["eta2"].max()) * 1.05

pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)
print(df_heat.group_by("windows", "panel", maintain_order=True).agg(
    pl.len().alias("cells"),
    pl.col("eta2").null_count().alias("excluded"),
    pl.col("eta2").max().alias("max_eta2"),
    pl.col("k").filter(pl.col("eta2") == pl.col("eta2").max()).first().alias("at_k"),
    pl.col("kp").filter(pl.col("eta2") == pl.col("eta2").max()).first().alias("at_kp")))
print("colour ramp top (0.99 quantile): 5mC", vmax_5mc, "m6A", vmax_m6a)
print(df_profiles)

# ---- styling, cosmetic only
VIEW_COLORS = {"forward view": "#33302e", "reverse view": "#2a9d8f"}
HEAT = ["#ffffff", "#104281"]
EXCLUDED = "#dcdcdc"  # grey = the modification site, whose base positions are constant
EDGE = "#52514e"
SIDE = 210
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

# (a) 5mC windows, forward and reverse view: variance of the IPD at each position explained by the base at each position
panels_a = []
for i, view in enumerate(C5_VIEWS):
    in_panel = (pl.col("windows") == "5mC") & (pl.col("panel") == view)
    x = alt.X("x0:Q").scale(domain=[-0.5, SIZE_5MC - 0.5], nice=False).axis(values=list(range(0, SIZE_5MC, 5)), grid=False).title("base position in the window")
    y = alt.Y("y0:Q").scale(domain=[-0.5, SIZE_5MC - 0.5], nice=False).axis(values=list(range(0, SIZE_5MC, 5)), grid=False).title("IPD position in the window" if i == 0 else None)
    panels_a.append(alt.layer(
        alt.Chart(df_heat.filter(in_panel & pl.col("eta2").is_not_null())).mark_rect().encode(
            x, alt.X2("x1:Q"), y, alt.Y2("y1:Q"),
            alt.Color("eta2:Q").scale(domain=[0, vmax_5mc], range=HEAT, interpolate="rgb", clamp=True).title("variance explained")),
        alt.Chart(df_heat.filter(in_panel & pl.col("eta2").is_null())).mark_rect(color=EXCLUDED).encode(x, alt.X2("x1:Q"), y, alt.Y2("y1:Q")),
        alt.Chart(pl.DataFrame([{"edge": e, "x": kp, "y": kp + shift} for e, shift in BAND for kp in (-0.5, SIZE_5MC - 0.5)]))
        .mark_line(strokeDash=[4, 3], strokeWidth=0.8, color=EDGE, clip=True).encode(alt.X("x:Q"), alt.Y("y:Q"), alt.Detail("edge:N")),
    ).properties(width=SIDE, height=SIDE, title=alt.TitleParams(view, **PANEL)))
row_a = alt.hconcat(*panels_a, spacing=24).properties(title=alt.TitleParams("a", **LETTER))

# (b) m6A windows, forward view (T in the read) and reverse view (A in the read)
panels_b = []
for i, view in enumerate(M6_VIEWS):
    in_panel = (pl.col("windows") == "m6A") & (pl.col("panel") == view)
    x = alt.X("x0:Q").scale(domain=[-0.5, SIZE_M6A - 0.5], nice=False).axis(values=list(range(0, SIZE_M6A, 5)), grid=False).title("base position in the window")
    y = alt.Y("y0:Q").scale(domain=[-0.5, SIZE_M6A - 0.5], nice=False).axis(values=list(range(0, SIZE_M6A, 5)), grid=False).title("IPD position in the window" if i == 0 else None)
    panels_b.append(alt.layer(
        alt.Chart(df_heat.filter(in_panel & pl.col("eta2").is_not_null())).mark_rect().encode(
            x, alt.X2("x1:Q"), y, alt.Y2("y1:Q"),
            alt.Color("eta2:Q").scale(domain=[0, vmax_m6a], range=HEAT, interpolate="rgb", clamp=True).title("variance explained")),
        alt.Chart(df_heat.filter(in_panel & pl.col("eta2").is_null())).mark_rect(color=EXCLUDED).encode(x, alt.X2("x1:Q"), y, alt.Y2("y1:Q")),
        alt.Chart(pl.DataFrame([{"edge": e, "x": kp, "y": kp + shift} for e, shift in BAND for kp in (-0.5, SIZE_M6A - 0.5)]))
        .mark_line(strokeDash=[4, 3], strokeWidth=0.8, color=EDGE, clip=True).encode(alt.X("x:Q"), alt.Y("y:Q"), alt.Detail("edge:N")),
    ).properties(width=SIDE, height=SIDE, title=alt.TitleParams(view, **PANEL)))
row_b = alt.hconcat(*panels_b, spacing=24).properties(title=alt.TitleParams("b", **LETTER))

# (c) the same dependence against the offset of the base, pooled over positions
panels_c = []
for i, facet in enumerate(["5mC windows", "m6A windows"]):
    y = alt.Y("eta2:Q").scale(domain=[0, y_max_c]).title("variance explained" if i == 0 else None)
    if i > 0:
        y = y.axis(labels=False, ticks=False)
    panels_c.append(alt.Chart(df_profiles.filter(pl.col("facet") == facet)).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
        alt.X("d:Q").axis(values=list(range(-4, 5)), format="d").title("offset of the base from the IPD position"), y,
        alt.Color("view:N").scale(domain=list(VIEW_COLORS), range=list(VIEW_COLORS.values())).title(None),
    ).properties(width=SIDE, height=190, title=alt.TitleParams(facet, **PANEL)))
row_c = alt.hconcat(*panels_c, spacing=24).properties(title=alt.TitleParams("c", **LETTER))

chart = (
    alt.vconcat(row_a, row_b, row_c, spacing=28)
    .resolve_scale(color="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s5_strand_views.svg")))
chart.save(str(Path(__file__).with_name("s5_strand_views.png")), ppi=300)
