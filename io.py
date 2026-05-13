from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd


def read_sample(path: Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows)


def iter_layoffs_by_year(
    path: Path, chunksize: int = 200_000
) -> Iterator[pd.DataFrame]:
    usecols = ["year", "layoffs"]
    return pd.read_csv(path, chunksize=chunksize, usecols=usecols)


def aggregate_layoffs_by_year_full(path: Path, chunksize: int = 200_000) -> pd.DataFrame:
    totals: dict[int, float] = {}
    for chunk in iter_layoffs_by_year(path, chunksize=chunksize):
        g = chunk.groupby("year")["layoffs"].sum()
        for y, v in g.items():
            totals[int(y)] = totals.get(int(y), 0.0) + float(v)
    return (
        pd.DataFrame(
            {"year": list(totals.keys()), "total_layoffs": list(totals.values())}
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
