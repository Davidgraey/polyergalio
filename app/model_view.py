"""The Model and Code sections every page shares: what is inside a model, and the source that defines it."""

import dis
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import CodeType, ModuleType
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from diagrams import plot_graph, plot_parts
from matplotlib.figure import Figure
from polyergalio.models.network import Network
from polyergalio.profiling.profiling import named_estimators
from polyergalio.visuals.nnet_visuals import plot_network

REPOSITORY = Path(__file__).resolve().parents[1]
MODEL_PACKAGES = ("polyergalio.models", "polyergalio.encoders")
INDENT = "\u2003"
PAGE_WIDTH = 12.0
GRAPH_WIDTHS = (4.8, 7.5)
INCHES_PER_UNIT = 0.85


@dataclass
class ModelView:
    """
    One thing to look inside of.

    build : returns the model object; None from it means there is no model yet
    steps : (from, to) label pairs of what the model does, for one whose object does not show it
    """

    build: Optional[Callable] = None
    steps: Optional[list] = None


def model_sections(key: str, views: dict[str, ModelView], code: Optional[dict[str, Callable]] = None, classes: tuple = ()) -> None:
    """
    Two closed expanders, Model and Code; neither does any work until it is opened. Without code and classes there is only
    the first.

    Parameters
    ----------
    key : unique widget prefix
    views : what can be looked at, by name
    code : functions that build the model, by heading; the library classes they use are found from them
    classes : further library classes the model is, or is made of
    """
    model_section = st.expander("Model", key=f"{key}_model_section", on_change="rerun", icon=":material/schema:")
    if model_section.open:
        with model_section:
            show_model(key, views)
    if not code and not classes:
        return
    code_section = st.expander("Code", key=f"{key}_code_section", on_change="rerun", icon=":material/code:")
    if code_section.open:
        with code_section:
            show_code(key, views, code or {}, classes)


# --------------- model ---------------


def show_model(key: str, views: dict[str, ModelView]) -> None:
    """The chosen view: its steps or its graph, the parts it is made of, and what each part learns."""
    names = list(views)
    name = names[0] if len(names) == 1 else st.selectbox("Look inside", names, key=f"{key}_model_choice_{len(names)}")
    view = views[name]
    model = view.build() if view.build else None
    if view.steps:
        draw(plot_graph(view.steps))
    if model is None:
        if view.build:
            st.caption("Run the page to see the model's parts.")
        return
    parts = named_estimators(model)
    sized = len(parts) > 1 and getattr(model, "num_parameters", 0) > 0
    if isinstance(model, Network):
        graph = network_graph(model)
        width = graph.get_figwidth()
        beside, inside = st.columns([width, PAGE_WIDTH - width])
        with beside:
            st.caption("Data runs from top to bottom. Dashed lines skip over layers.")
            draw(graph)
    else:
        width, inside = 0, st.container()
    if sized:
        with inside:
            st.caption("Each box holds the boxes to its right. Height is the number of parameters; parts without any are drawn thin.")
            draw(plot_parts([(label, member.num_parameters) for label, member in parts], width=PAGE_WIDTH - width))
    st.dataframe(part_table(parts), hide_index=True)


def network_graph(model: Network) -> Figure:
    """The network's nodes from top to bottom, as wide as its widest row needs."""
    axes = plot_network(model, figsize=(GRAPH_WIDTHS[0], 0.95 * len(model.nodes) + 0.8), x_spacing=3.2, y_spacing=1.5,
                        box_width=2.8, box_height=1.0, fontsize=10, label_width=20)
    axes.figure.set_figwidth(np.clip(INCHES_PER_UNIT * np.ptp(axes.get_xlim()), *GRAPH_WIDTHS))
    return axes.figure


def draw(figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


def part_table(parts: list[tuple]) -> pd.DataFrame:
    """One row per part, indented by depth: class, parameters, the arrays it learns itself, and its shapes."""
    rows = []
    for label, member in parts:
        shapes = getattr(member, "shapes", None) or {}
        if not isinstance(shapes, dict):
            shapes = {}
        rows.append({
            "part": INDENT * label.count("/") + label.rsplit("/", 1)[-1],
            "class": type(member).__name__,
            "parameters": member.num_parameters,
            "learns": ", ".join(own_arrays(member)),
            "takes": shape_text(shapes.get("input", ())),
            "gives": shape_text(shapes.get("output", ())),
        })
    return pd.DataFrame(rows)


def own_arrays(member) -> list[str]:
    """Name and shape of every parameter array held by the part itself."""
    held = ((name, getattr(member, name, None)) for name in getattr(member, "parameter_names", ()))
    return [f"{name} {' × '.join(map(str, value.shape))}" for name, value in held if isinstance(value, np.ndarray)]


def shape_text(shapes: tuple) -> str:
    """Per-sample shapes, any standing for a free length."""
    return " and ".join(" × ".join("any" if size is None else str(size) for size in shape) for shape in shapes)


# --------------- code ---------------


def show_code(key: str, views: dict[str, ModelView], code: dict[str, Callable], classes: tuple) -> None:
    """How the model is built, the library classes it is made of, and the source of any of them."""
    for heading, item in code.items():
        st.markdown(f"##### {heading}")
        show_source(item)
    used = dict.fromkeys([*used_classes(*code.values()), *classes])
    st.markdown("##### Models and layers used")
    st.code(import_lines(list(used)), language="python")
    models = [view.build() for view in views.values() if view.build]
    parts = dict.fromkeys(type(member) for model in models if model is not None for _, member in named_estimators(model))
    inner = [part for part in parts if part not in used]
    if inner:
        st.caption("Built inside them: " + ", ".join(f"`{part.__name__}`" for part in inner))
    chosen = st.selectbox("Show the source of", [*used, *inner], format_func=lambda item: item.__name__, key=f"{key}_class_choice")
    show_source(chosen, height=600)


def show_source(item, height: int | str = "content") -> None:
    """The file an object is written in, and its source; a source taller than height scrolls."""
    source = inspect.getsource(item)
    st.caption(f"`{Path(inspect.getfile(item)).resolve().relative_to(REPOSITORY)}`")
    st.code(source, language="python", height="content" if source.count("\n") < 24 else height)


def used_classes(*items) -> list[type]:
    """Library classes that functions refer to, directly or through this repository's own helpers."""
    found, seen = {}, set()

    def visit(value) -> None:
        if isinstance(value, (dict, list, tuple)):
            for member in value.values() if isinstance(value, dict) else value:
                visit(member)
            return
        if not (inspect.isclass(value) or inspect.isfunction(value)) or value in seen or value.__module__ == "builtins":
            return
        seen.add(value)
        if value.__module__.startswith("polyergalio"):
            if inspect.isclass(value) and value.__module__.startswith(MODEL_PACKAGES) and not issubclass(value, Enum):
                found[value] = None
        elif in_repository(value):
            visit(getattr(value, "__bases__", ()))
            for function in vars(value).values() if inspect.isclass(value) else (value,):
                if inspect.isfunction(function):
                    for used in globals_used(function):
                        visit(used)

    for item in items:
        visit(item)
    return sorted(found, key=lambda value: (value.__module__, value.__name__))


def in_repository(item) -> bool:
    """Whether a module, class or function is written in this repository."""
    module = item if isinstance(item, ModuleType) else sys.modules.get(item.__module__)
    return Path(getattr(module, "__file__", None) or "/").resolve().is_relative_to(REPOSITORY)


def globals_used(function: Callable) -> list:
    """Objects a function looks up in its module, and in this repository's modules it names, nested functions included."""
    scope, found, sources = function.__globals__, [], [function.__code__]
    while sources:
        source = sources.pop()
        sources += [constant for constant in source.co_consts if isinstance(constant, CodeType)]
        owner = None
        for instruction in dis.get_instructions(source):
            if instruction.opname == "LOAD_GLOBAL":
                owner = scope.get(instruction.argval)
                found.append(owner)
            elif instruction.opname == "LOAD_ATTR" and isinstance(owner, ModuleType) and in_repository(owner):
                found.append(vars(owner).get(instruction.argval))
                owner = None
            else:
                owner = None
    return found


def import_lines(items: list) -> str:
    """One import per module, naming the classes used from it."""
    modules = {}
    for item in items:
        modules.setdefault(item.__module__, []).append(item.__name__)
    return "\n".join(f"from {module} import {', '.join(sorted(names))}" for module, names in sorted(modules.items()))
