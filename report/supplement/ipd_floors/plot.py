"""Supplement Fig S1: the no-model IPD floor of both benchmarks, one window position at a time.

Every window position is used alone as a classifier: the val3 rows are ranked by the raw IPD at that position,
with no model and no fit. The floor of a benchmark is its best single position, and it is the dashed floor line
of the main figures. Each panel is drawn in the metric its benchmark is reported in, so the labelled value is
that line: Fig 1c and Fig 2d for 5mC, Fig 3 for m6A.

(a) 5mC windows: AUROC per position. Grey band: the CpG (positions 15 and 16). The y axis starts at 0.5, the
    AUROC of a constant score.
(b) m6A windows: AUPR at natural prevalence per position. Grey band: the modified site (position 15). Only
    positions 8 .. 22 hold the source window; the rest of the row is padding and is not drawn. Dashed: the
    positive rate, which is the AUPR of a constant score.

Every number drawn is computed by the two anchors; this script only draws.
Sources: analysis/5mc_ipd_floor_v3/stats.json, analysis/m6a_ipd_floor/stats.json.
Outputs land beside this script.

  python report/supplement/ipd_floors/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
C5 = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())
M6 = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())
INK = "#33302e"    # the floor is no model, so it takes the neutral ink and none of the series colours
MUTED = "#52514e"  # labels
SITE = "#dcdcdc"   # grey = the modification site, as in the strand-view figure
RULE = "#9c9c9c"   # dashed reference rule, as in the main figures
WIDTH, HEIGHT = 330, 220
N_POSITIONS = 32
Y_5MC = [0.5, 0.64]  # AUROC, from the level of a constant score
Y_M6A = [0.0, 1.0]   # AUPR
TITLE_5MC, TITLE_M6A = "val3 AUROC", "val3 AUPR, natural prevalence"

# ---------------------------------------------------------------- data
first_real, last_real = M6["window_positions"]
scan_5mc = pl.DataFrame({"position": range(N_POSITIONS), "score": C5["per_position_ipd_auroc"]})
scan_m6a = pl.DataFrame({"position": range(N_POSITIONS), "score": M6["per_position_ipd_aupr"]}).filter(
    pl.col("position").is_between(first_real, last_real))
padding = pl.DataFrame({"position": [(first_real - 1) / 2, (last_real + N_POSITIONS) / 2], "y": [0.5, 0.5], "label": ["padding", "padding"]})  # label spots

# ---------------------------------------------------------------- panels
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)


def y_of(field, domain, title):
    """The y encoding of one layer; every layer of a panel names the same domain and title so the layers share one axis."""
    return alt.Y(f"{field}:Q").scale(domain=domain, zero=False, nice=False).title(title)


def panel(scan, floor_position, site, site_label, y_title, y_domain, title):
    """One scan: the grey site band, the score at every position, and the value of the best position."""
    x = alt.X("position:Q").scale(domain=[-0.5, N_POSITIONS - 0.5], nice=False).axis(values=list(range(0, N_POSITIONS, 5)), grid=False).title("window position")
    y = y_of("score", y_domain, y_title)
    band = alt.Chart(pl.DataFrame({"x0": [site[0] - 0.5], "x1": [site[1] + 0.5], "top": [y_domain[1]], "label": [site_label]}))
    site_band = band.mark_rect(color=SITE).encode(alt.X("x0:Q").scale(domain=[-0.5, N_POSITIONS - 0.5], nice=False), alt.X2("x1:Q"))
    site_text = band.mark_text(align="right", baseline="top", dx=-4, dy=2, fontSize=9, color=MUTED).encode(alt.X("x0:Q"), y_of("top", y_domain, y_title), alt.Text("label:N"))
    line = alt.Chart(scan).mark_line(strokeWidth=2, strokeJoin="round", color=INK, point=alt.OverlayMarkDef(filled=True, size=28, color=INK)).encode(x, y)
    best = alt.Chart(scan.filter(pl.col("position") == floor_position)).mark_text(align="left", baseline="middle", dx=8, fontSize=10, color=INK).encode(
        x, y, alt.Text("score:Q", format=".3f"))
    return alt.layer(site_band, site_text, line, best).properties(width=WIDTH, height=HEIGHT, title=alt.TitleParams(title, fontWeight="normal"))


panel_5mc = panel(scan_5mc, C5["floor"]["position"], (C5["center_index"], C5["center_index"] + 1), "CpG",
                  TITLE_5MC, Y_5MC, "5mC windows")
panel_m6a = panel(scan_m6a, M6["floor"]["position"], (M6["center_index"], M6["center_index"]), "m6A site",
                  TITLE_M6A, Y_M6A, "m6A windows")
chance = alt.Chart(pl.DataFrame({"y": [M6["pos_rate"]], "x": [-0.5], "label": ["positive rate"]}))
chance_rule = chance.mark_rule(strokeDash=[4, 4], color=RULE).encode(y_of("y", Y_M6A, TITLE_M6A))
chance_text = chance.mark_text(align="left", baseline="bottom", dx=3, dy=-2, fontSize=9, color=RULE).encode(alt.X("x:Q"), y_of("y", Y_M6A, TITLE_M6A), alt.Text("label:N"))
padding_text = alt.Chart(padding).mark_text(fontSize=9, color=RULE).encode(alt.X("position:Q"), y_of("y", Y_M6A, TITLE_M6A), alt.Text("label:N"))
panel_m6a = alt.layer(chance_rule, chance_text, padding_text, panel_m6a)

# a one-panel row carries the panel letter, as the rows of the other figures do
chart = (
    alt.hconcat(alt.hconcat(panel_5mc).properties(title=letter("a")), alt.hconcat(panel_m6a).properties(title=letter("b")), spacing=28)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s1_ipd_floors.svg"))
chart.save(str(OUT / "s1_ipd_floors.png"), ppi=300)
print(f"wrote {OUT}/s1_ipd_floors.svg/.png")
