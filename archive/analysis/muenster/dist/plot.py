import polars as pl
import altair as alt
import pathlib
import zarr
import os

alt.data_transformers.enable("vegafusion")

mc = zarr.open_array("data/01_processed/atlas.zarr", mode="r")
print(mc.shape)
df = pl.DataFrame({})
