"""Supplement Fig S1: the no-model IPD floor of both benchmarks. Reads the two anchors (per window position, the
val3 score of ranking the rows by the raw IPD at that position alone: AUROC for the 5mC windows, AUPR at natural
prevalence for the m6A windows) and draws the score at every position with the best one labelled. That best position
is the dashed floor line of Fig 1c, 2d and 3; nothing is computed here."""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
C5 = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())
M6 = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())
N_POSITIONS = 32
Y_5MC = [0.5, 0.64]  # AUROC, from the level of a constant score
Y_M6A = [0.0, 1.0]   # AUPR
FLOOR_5MC, FLOOR_M6A = C5["floor"]["position"], M6["floor"]["position"]  # the best single position of each benchmark
first_real, last_real = M6["window_positions"]  # the m6A source window; the rest of the row is padding

df_scan_5mc = pl.DataFrame({"position": range(N_POSITIONS), "score": C5["per_position_ipd_auroc"]})
df_scan_m6a = pl.DataFrame({"position": range(N_POSITIONS), "score": M6["per_position_ipd_aupr"]}).filter(
    pl.col("position").is_between(first_real, last_real))

pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)
print(df_scan_5mc)
print(df_scan_m6a)
print(df_scan_5mc.filter(pl.col("position") == FLOOR_5MC), df_scan_m6a.filter(pl.col("position") == FLOOR_M6A))
print("m6A positive rate, the AUPR of a constant score:", M6["pos_rate"])

# ---- styling, cosmetic only
INK = "#33302e"    # the floor is no model, so it takes the neutral ink and none of the series colours
MUTED = "#52514e"  # labels
SITE = "#dcdcdc"   # grey = the modification site, as in the strand-view figure
RULE = "#9c9c9c"   # dashed reference rule, as in the main figures
WIDTH, HEIGHT = 330, 220
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")

x = alt.X("position:Q").scale(domain=[-0.5, N_POSITIONS - 0.5], nice=False).axis(values=list(range(0, N_POSITIONS, 5)), grid=False).title("window position")
x_band = alt.X("x0:Q").scale(domain=[-0.5, N_POSITIONS - 0.5], nice=False)

# (a) 5mC windows: AUROC per position, the CpG shaded
y_5mc = alt.Y("score:Q").scale(domain=Y_5MC, zero=False, nice=False).title("val3 AUROC")
y_5mc_top = alt.Y("top:Q").scale(domain=Y_5MC, zero=False, nice=False).title("val3 AUROC")
site_5mc = alt.Chart(pl.DataFrame({"x0": [C5["center_index"] - 0.5], "x1": [C5["center_index"] + 1 + 0.5], "top": [Y_5MC[1]], "label": ["CpG"]}))
panel_5mc = alt.layer(
    site_5mc.mark_rect(color=SITE).encode(x_band, alt.X2("x1:Q")),
    site_5mc.mark_text(align="right", baseline="top", dx=-4, dy=2, fontSize=9, color=MUTED).encode(alt.X("x0:Q"), y_5mc_top, alt.Text("label:N")),
    alt.Chart(df_scan_5mc).mark_line(strokeWidth=2, strokeJoin="round", color=INK, point=alt.OverlayMarkDef(filled=True, size=28, color=INK)).encode(x, y_5mc),
    alt.Chart(df_scan_5mc.filter(pl.col("position") == FLOOR_5MC)).mark_text(align="left", baseline="middle", dx=8, fontSize=10, color=INK).encode(
        x, y_5mc, alt.Text("score:Q", format=".3f")),
).properties(width=WIDTH, height=HEIGHT, title=alt.TitleParams("5mC windows", **PANEL))

# (b) m6A windows: AUPR per position over the source window, the site shaded, the positive rate dashed
y_m6a = alt.Y("score:Q").scale(domain=Y_M6A, zero=False, nice=False).title("val3 AUPR, natural prevalence")
y_m6a_top = alt.Y("top:Q").scale(domain=Y_M6A, zero=False, nice=False).title("val3 AUPR, natural prevalence")
y_m6a_y = alt.Y("y:Q").scale(domain=Y_M6A, zero=False, nice=False).title("val3 AUPR, natural prevalence")
site_m6a = alt.Chart(pl.DataFrame({"x0": [M6["center_index"] - 0.5], "x1": [M6["center_index"] + 0.5], "top": [Y_M6A[1]], "label": ["m6A site"]}))
chance = alt.Chart(pl.DataFrame({"y": [M6["pos_rate"]], "x": [-0.5], "label": ["positive rate"]}))
panel_m6a = alt.layer(
    site_m6a.mark_rect(color=SITE).encode(x_band, alt.X2("x1:Q")),
    site_m6a.mark_text(align="right", baseline="top", dx=-4, dy=2, fontSize=9, color=MUTED).encode(alt.X("x0:Q"), y_m6a_top, alt.Text("label:N")),
    alt.Chart(df_scan_m6a).mark_line(strokeWidth=2, strokeJoin="round", color=INK, point=alt.OverlayMarkDef(filled=True, size=28, color=INK)).encode(x, y_m6a),
    alt.Chart(df_scan_m6a.filter(pl.col("position") == FLOOR_M6A)).mark_text(align="left", baseline="middle", dx=8, fontSize=10, color=INK).encode(
        x, y_m6a, alt.Text("score:Q", format=".3f")),
).properties(width=WIDTH, height=HEIGHT, title=alt.TitleParams("m6A windows", **PANEL))
panel_m6a = alt.layer(
    chance.mark_rule(strokeDash=[4, 4], color=RULE).encode(y_m6a_y),
    chance.mark_text(align="left", baseline="bottom", dx=3, dy=-2, fontSize=9, color=RULE).encode(alt.X("x:Q"), y_m6a_y, alt.Text("label:N")),
    alt.Chart(pl.DataFrame({"position": [(first_real - 1) / 2, (last_real + N_POSITIONS) / 2], "y": [0.5, 0.5], "label": ["padding", "padding"]}))
    .mark_text(fontSize=9, color=RULE).encode(alt.X("position:Q"), y_m6a_y, alt.Text("label:N")),
    panel_m6a,
)

# a one-panel row carries the panel letter, as the rows of the other figures do
chart = (
    alt.hconcat(alt.hconcat(panel_5mc).properties(title=alt.TitleParams("a", **LETTER)),
                alt.hconcat(panel_m6a).properties(title=alt.TitleParams("b", **LETTER)), spacing=28)
    .configure_axis(**AXIS)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s1_ipd_floors.svg")))
chart.save(str(Path(__file__).with_name("s1_ipd_floors.png")), ppi=300)
