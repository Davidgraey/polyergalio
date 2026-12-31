"""Draw the parts of a prompt or a generated version: text, numbers, tables, series and images."""

from typing import Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from interface.formatting import paragraphs, plain
from storage.dataset import find_image
from storage.project import DATASETS_FOLDER
from tasks.versions import part_kind, read_pixels

PIXEL_WIDTH, SERIES_HEIGHT, TABLE_ROWS = 256, 160, 12


def show_parts(parts: dict, named: bool, limits: Optional[dict] = None) -> None:
    """
    Parameters
    ----------
    parts : part name -> content
    named : whether to write each part's name above it
    limits : series name -> (lowest, highest), so that series drawn apart share an axis
    """
    numbers = {name: value for name, value in parts.items() if part_kind(name, value) == "number"}
    for name, value in parts.items():
        kind = part_kind(name, value)
        if kind == "number":
            continue
        if named:
            st.caption(plain(name))
        if kind == "text":
            st.markdown(paragraphs(value) if value.strip() else "*Empty text*")
        elif kind == "image":
            show_image_file(value)
        elif kind == "pixels":
            show_pixels(read_pixels(value))
        elif kind == "row":
            show_row(value)
        elif kind == "table":
            show_table_part(value)
        else:
            show_series(value, (limits or series_limits([parts]))[name])
    if numbers:
        show_row(numbers)


def show_image_file(name: str) -> None:
    source = name if name.startswith("data:") else find_image(DATASETS_FOLDER, name)
    if source is None:
        st.warning(f"Image not found: {plain(name)}", icon=":material/broken_image:")
    else:
        st.image(source if isinstance(source, str) else str(source))


def show_pixels(pixels: np.ndarray) -> None:
    """Small images are enlarged with sharp pixels."""
    factor = max(PIXEL_WIDTH // pixels.shape[1], 1)
    st.image(pixels.repeat(factor, axis=0).repeat(factor, axis=1))


def number_text(value) -> str:
    if value is None:
        return ""
    return plain(f"{value:,.4f}".rstrip("0").rstrip(".") if isinstance(value, float) else value)


def show_row(row: dict) -> None:
    cells = [(plain(name), number_text(value)) for name, value in row.items()]
    st.table(pd.DataFrame(cells, columns=["field", "value"]), hide_index=True, hide_header=True)


def show_table_part(rows: list) -> None:
    table = pd.DataFrame(rows)
    table.columns = [str(name) for name in table.columns]
    st.dataframe(table, hide_index=True, width="stretch", height="content" if len(rows) <= TABLE_ROWS else 420)


def show_series(values: list, limits: tuple[float, float]) -> None:
    points = pd.DataFrame({"step": range(len(values)), "value": values})
    st.altair_chart(
        alt.Chart(points, height=SERIES_HEIGHT).mark_line(point=len(values) <= 30).encode(
            x=alt.X("step:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=limits, nice=False, zero=False)),
        ),
        width="stretch",
    )


def series_limits(parts: list[dict]) -> dict[str, tuple[float, float]]:
    """The lowest and highest value of each series, over every version that has it."""
    values = {}
    for name, value in (item for group in parts for item in group.items()):
        if part_kind(name, value) == "series":
            values.setdefault(name, []).extend(value)
    limits = {}
    for name, found in values.items():
        low, high = float(np.nanmin(found)), float(np.nanmax(found))
        margin = 0.05 * (high - low) or 1.0
        limits[name] = (low - margin, high + margin)
    return limits
