"""Empirical distributions of what the ssl_58 encoder sees (from collect.py's samples.parquet).

(a) masked fraction per crop   (b) masked and visible run lengths   (c) visible positions per receptive field
(d) IPD codec values as stored   (e) IPD after normalisation vs as seen by the encoder (the spike at 0 is the mask)
(f) padded fraction per crop.  Outputs ssl_input_view.svg / .png beside this script.

  python analysis/ssl_input_view/plot.py
"""

from pathlib import Path

import altair as alt
import polars as pl

OUT = Path(__file__).resolve().parent
S = pl.read_parquet(OUT / "samples.parquet")


def hist(quantity, width, lo, hi, label=None):
    """Pre-binned histogram as a density (share of samples per bin), so overlays are comparable."""
    d = S.filter((pl.col("quantity") == quantity) & (pl.col("value") >= lo) & (pl.col("value") <= hi))
    n = d.height
    return (d.with_columns(((pl.col("value") - lo) / width).floor().cast(pl.Int64).alias("b"))
            .group_by("b").agg(pl.len().alias("n")).with_columns((pl.col("b") * width + lo).alias("x"), (pl.col("n") / n).alias("share"),
                                                                pl.lit(label or quantity).alias("series")))


def bars(d, x_title, y_title="share of samples", color=None, w=220):
    enc = [alt.X("x:Q").title(x_title), alt.Y("share:Q", stack=None).title(y_title)]  # overlay, never stack the two series
    if color:
        enc.append(alt.Color("series:N").title(None))
    return alt.Chart(d).mark_bar(opacity=0.75).encode(*enc).properties(width=w, height=160)


a = bars(hist("masked_fraction", 0.02, 0, 1), "masked fraction of real positions per crop")
b = bars(pl.concat([hist("run_masked", 2, 0, 120, "masked run"), hist("run_visible", 2, 0, 120, "visible run")]), "run length (positions, clipped at 120)", color=True)
c = bars(hist("visible_in_rf", 1, 0, 27), "visible kinetics positions per receptive field (27)")
d = bars(hist("ipd_raw", 4, 0, 255), "IPD codec value as stored")
e = bars(pl.concat([hist("ipd_norm", 0.1, -4, 4, "after normalisation"), hist("ipd_seen", 0.1, -4, 4, "as seen (masked = 0)")]), "IPD, z-scored log1p", color=True)
f = bars(hist("pad_fraction", 0.02, 0, 1), "padded fraction per crop")
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold")
chart = (alt.vconcat(alt.hconcat(a.properties(title=letter("a")), b.properties(title=letter("b")), c.properties(title=letter("c")), spacing=24),
                     alt.hconcat(d.properties(title=letter("d")), e.properties(title=letter("e")), f.properties(title=letter("f")), spacing=24), spacing=24)
         .resolve_scale(color="independent").configure_axis(labelFontSize=10, titleFontSize=10).configure_legend(labelFontSize=10).configure_view(strokeWidth=0))
chart.save(str(OUT / "ssl_input_view.svg"))
chart.save(str(OUT / "ssl_input_view.png"), ppi=200)
print(f"wrote {OUT}/ssl_input_view.svg/.png")
