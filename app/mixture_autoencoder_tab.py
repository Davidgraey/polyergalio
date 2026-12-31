"""Mixture autoencoder page: a GMVAE that sorts its data into components and generates from each."""

import gmvae_generate_example as example
import numpy as np
import streamlit as st
from common import emit_figure, emit_metrics, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.visuals.figure_utils import shared_legend

MODEL_KEY = "gmvae_model"
DIAGRAM = [
    ("Data y", "Recognition network"),
    ("Recognition network", "Latent x"),
    ("Recognition network", "Style w"),
    ("Style w", "Prior network: one Gaussian per component"),
    ("Prior network: one Gaussian per component", "Which component? Bayes' rule"),
    ("Latent x", "Which component? Bayes' rule"),
    ("Latent x", "Observation network"),
    ("Observation network", "Reconstruction"),
]


def train(arms: int, components: int, constraint: float, steps: int, seed: int) -> None:
    """Fit the mixture autoencoder on pinwheel points and compare its components with the arms."""
    seed_layers(seed)
    data = RandomDatasetGenerator(random_seed=seed)
    x, _ = example.draw_arms(data, example.NUM_TRAIN, arms)
    held_out, labels = example.draw_arms(data, example.NUM_HELD_OUT, arms)
    layer = example.build_layer(x.shape[1], components, constraint)
    history = example.train(layer, x, steps)
    found = layer.cluster(held_out).argmax(axis=1)
    keep({MODEL_KEY: dict(layer=layer, x=held_out)})
    explained = 1 - ((layer(held_out) - held_out) ** 2).sum() / ((held_out - held_out.mean(axis=0)) ** 2).sum()
    emit_metrics(match_with_the_arms=float(example.purity(found, labels)), components_used=len(np.unique(found)),
                 variance_reconstructed=float(explained))
    emit_figure("Did it find the arms?", example.plot_clusters(held_out, labels, found),
                "The model never sees the left picture's colours. The match counts points whose component mostly holds their arm.")
    emit_figure("Inside: the latent space", layer.plot_latent(held_out, found),
                "Each component is a Gaussian with contours at one and two standard deviations, and dots are encoded points. "
                "The curled arms have been straightened into round heaps, which is what makes them easy to tell apart.")
    emit_figure("Ask for more of one kind", example.plot_generated(layer, held_out),
                "Points generated from the whole mixture, then from one component at a time, over the data in gray.")
    emit_figure("What lies between two kinds", example.plot_walk(layer, held_out),
                "Straight lines between component centres, and what they decode to. Where a line crosses empty space the "
                "model has to invent.")
    emit_figure("Training", example.plot_history(history, constraint),
                "z_prior is how much the choice of component says about a point. The information constraint keeps the model "
                "from giving up on it early, when ignoring the components would be cheaper.")


def show_component() -> None:
    """Generation from a chosen component at a chosen style."""
    stored = st.session_state[MODEL_KEY]
    layer = stored["layer"]
    st.markdown("##### Turn the style dial")
    st.caption("The style w moves and reshapes every component at once. Pick a component and a style and see what is generated.")
    columns = st.columns(3)
    component = int(columns[0].selectbox("Component", range(layer.num_components), key=f"gmvae_component_{layer.num_components}"))
    style = [columns[index + 1].slider(f"Style {index + 1}", -2.5, 2.5, 0.0, 0.25, key=f"gmvae_style_{index}") for index in range(2)]
    points = layer.generate(400, components=component, w=np.array(style))
    figure = example.plt.figure(figsize=(12, 6))
    data_axis, latent_axis = figure.subplots(1, 2)
    data_axis.scatter(*stored["x"].T, s=4, color="lightgray", label="data")
    data_axis.scatter(*points.T, s=10, color=example.COLORS(component), label="generated")
    data_axis.set(title=f"component {component}", aspect="equal")
    layer.plot_latent(stored["x"], w=np.array(style), axis=latent_axis)
    shared_legend(figure)
    show_figure(figure)


def render() -> None:
    intro(
        "Can a model sort data and make more of it at once?",
        "A mixture autoencoder squeezes each point into a small latent space whose prior is several Gaussians instead of "
        "one. To compress well it has to give each kind of data its own Gaussian, so clusters appear without labels, and "
        "drawing from one Gaussian generates that kind.",
        ["Does each arm get one component? Give it more or fewer components than arms.",
         "Set the information constraint to 0 and see whether it still bothers to use all its components.",
         "Generated points should follow the arm's curl, not just land near it."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings)
    arms = int(row.number_input("Arms in the data", 2, 8, example.ARMS, key="gmvae_arms"))
    components = int(row.number_input("Components", 2, 10, example.COMPONENTS, key="gmvae_components"))
    largest = float(np.log(components))
    constraint = row.slider("Information constraint", 0.0, round(largest - 0.05, 2), min(1.0, round(largest - 0.05, 2)), 0.05,
                                 key=f"gmvae_constraint_{components}")
    steps = int(row.number_input("Training steps", 200, 10000, example.STEPS, step=200, key="gmvae_steps"))
    seed = int(row.number_input("Seed", 0, 9999, example.SEED, key="gmvae_seed"))
    with inside:
        model_sections(
            "gmvae",
            {"GMVAEBlock": ModelView(lambda: example.build_layer(2, components, constraint), DIAGRAM)},
            {"The layer": example.build_layer},
        )
    with results:
        run_panel("gmvae", train, arms, components, constraint, steps, seed, label="Train")
        if MODEL_KEY in st.session_state:
            show_component()
