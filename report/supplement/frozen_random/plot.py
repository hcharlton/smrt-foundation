"""Supplement Fig S2: frozen SSL minus frozen random, 5mC val3 AUROC at 1,000 labels, one point per replicate against width.
The two arms of finetune_frozen_full_cpgv3 are paired by replicate (same label chunk and seed).
Source: data/02_analysis/ft_metrics.parquet (ft_collect).

  python report/supplement/frozen_random/plot.py
"""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

# --- cosmetics ---------------------------------------------------------------
POINT = dict(size=60, filled=True, color="black")
ZERO_LINE = dict(strokeDash=[6, 4], color="gray")
CLUSTER = 0.6  # share of each width's band left empty, so the five replicates sit in a tight cluster
WIDTH, HEIGHT = 360, 300
# -----------------------------------------------------------------------------

df_lift = (
    pl.scan_parquet(ROOT / "data/02_analysis/ft_metrics.parquet")
    .filter((pl.col("experiment") == "finetune_frozen_full_cpgv3") & (pl.col("size") == 1000))
    .select("init_name", "arch", "rep", "test_auroc")
    .collect()
    .pivot(on="init_name", index=["arch", "rep"], values="test_auroc")
    .with_columns(
        (pl.col("ssl_58_best") - pl.col("random")).alias("lift"),
        pl.col("arch").str.extract(r"d(\d+)").cast(pl.Int64).alias("width"))
    .sort("width", "rep")
)
assert df_lift.shape == (20, 6) and df_lift["lift"].null_count() == 0
print(df_lift)

points = alt.Chart(df_lift).mark_point(**POINT).encode(
    alt.X("width:O").title("width").axis(labelAngle=0).scale(paddingInner=CLUSTER),
    alt.XOffset("rep:N"),
    alt.Y("lift").title("frozen SSL - frozen random (AUROC)"),
)
zero = alt.Chart(pl.DataFrame({"lift": [0.0]})).mark_rule(**ZERO_LINE).encode(alt.Y("lift"))
chart = (points + zero).properties(width=WIDTH, height=HEIGHT)

chart.save(str(OUT / "s2_frozen_random.svg"))
chart.save(str(OUT / "s2_frozen_random.png"), ppi=300)
