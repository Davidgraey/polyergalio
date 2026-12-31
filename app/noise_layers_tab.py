"""Noise layers tab: GaussianNoiseLayer and VariationalNoiseLayer by hand, then trained inside autoencoders."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, run_panel, setting_row, show_figure
from model_view import ModelView, model_sections
from example_utilities import seed_layers, smooth
from NNet_noise_diffusion_example import (
    AUTOENCODER_STEPS,
    ENTROPY_WEIGHT,
    KL_WEIGHT,
    NOISE_KINDS,
    SEED,
    build_noise_autoencoder,
    plot_noise_layers,
    prior_summary,
    run_noise_layers,
)
from polyergalio.models.layers import GaussianNoiseLayer, VariationalNoiseLayer

SMOOTHING = 20
GAUSSIAN_STEPS = [
    ("Input x", "Output y"),
    ("Learned scale, one per feature", "Fresh noise times scale"),
    ("Input x", "Fresh noise times scale"),
    ("Fresh noise times scale", "Output y"),
]
VARIATIONAL_STEPS = [
    ("Mean and log variance", "Draw a latent z"),
    ("Draw a latent z", "KL: how far from the prior"),
    ("Learned mixture prior", "KL: how far from the prior"),
    ("Draw a latent z", "Output z"),
]


def gaussian_outputs(x: np.ndarray, scale: float, multiplicative: bool, noise_scale: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The layer's output in training and in eval."""
    seed_layers(seed)
    layer = GaussianNoiseLayer(1, scale, multiplicative, noise_scale=noise_scale)
    noisy = layer(x)
    layer.eval()
    return noisy, layer(x)


def variational_outputs(rows: np.ndarray, components: int, noise_scale: float, seed: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Latents drawn for rows of (mean, log variance), the KL to the prior, and draws from the prior."""
    seed_layers(seed)
    layer = VariationalNoiseLayer(2, components, noise_scale=noise_scale)
    samples = layer(rows)
    return samples, layer.kl_divergence, layer.sample_prior(600)


def show_gaussian_by_hand() -> None:
    with setting_row(st):
        scale = st.slider("Learned scale (standard deviation)", 0.01, 1.5, 0.3, 0.01, key="nl_scale")
        noise_scale = st.slider("noise_scale", 0.0, 1.0, 1.0, 0.05, key="nl_noise_scale")
        multiplicative = st.checkbox("Multiplicative", key="nl_multiplicative")
        seed = int(st.number_input("Seed", 0, 9999, SEED, key="nl_gaussian_seed"))
    x = np.linspace(-2.0, 2.0, 400)[:, None]
    noisy, clean = gaussian_outputs(x, scale, multiplicative, noise_scale, seed)
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.scatter(x[:, 0], noisy[:, 0], s=12, alpha=0.5, label="training")
    axis.plot(x[:, 0], clean[:, 0], "k", linewidth=1, label="eval: the identity")
    axis.set_xlabel("input")
    axis.set_ylabel("output")
    axis.legend()
    figure.tight_layout()
    show_figure(figure)
    st.caption("Additive noise has the same spread everywhere. Multiplicative noise grows with the size of the input and "
               "leaves zero untouched.")
    model_sections(
        "nl_gaussian",
        {"GaussianNoiseLayer": ModelView(lambda: GaussianNoiseLayer(1, scale, multiplicative, noise_scale=noise_scale), GAUSSIAN_STEPS)},
        classes=(GaussianNoiseLayer,),
    )


def show_variational_by_hand() -> None:
    with setting_row(st):
        components = int(st.slider("Prior components K", 1, 6, 1, key="nl_components"))
        mean_x = st.slider("Posterior mean, first latent", -3.0, 3.0, 1.0, 0.1, key="nl_mean_x")
        mean_y = st.slider("Posterior mean, second latent", -3.0, 3.0, 0.5, 0.1, key="nl_mean_y")
        log_variance = st.slider("Posterior log variance", -6.0, 2.0, -2.0, 0.25, key="nl_log_variance")
        noise_scale = st.slider("noise_scale", 0.0, 1.0, 1.0, 0.05, key="nl_vnl_noise_scale")
        seed = int(st.number_input("Seed", 0, 9999, SEED, key="nl_variational_seed"))
    rows = np.tile([mean_x, mean_y, log_variance, log_variance], (300, 1))
    samples, divergence, prior = variational_outputs(rows, components, noise_scale, seed)
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.scatter(prior[:, 0], prior[:, 1], s=10, c="lightgray", label="prior draws")
    axis.scatter(samples[:, 0], samples[:, 1], s=12, c="tab:red", alpha=0.6, label="posterior samples")
    axis.plot([mean_x], [mean_y], "k+", markersize=12, label="posterior mean (eval output)")
    axis.set_xlim(-5, 5)
    axis.set_ylim(-5, 5)
    axis.legend(loc="upper left")
    figure.tight_layout()
    show_figure(figure)
    exact = "analytic" if components == 1 else "single-sample estimate, averaged over the 300 rows"
    st.metric("KL(q || p)", f"{divergence:.3f}")
    st.caption(f"The KL is {exact}. It grows as the posterior moves away from the prior or narrows.")
    model_sections(
        "nl_variational",
        {"VariationalNoiseLayer": ModelView(lambda: VariationalNoiseLayer(2, components, noise_scale=noise_scale), VARIATIONAL_STEPS)},
        classes=(VariationalNoiseLayer,),
    )


def plot_autoencoder_losses(histories: dict) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for kind, history in histories.items():
        axis.plot(smooth(history["loss"]), label=kind)
    axis.set_yscale("log")
    axis.set_xlabel("Step")
    axis.set_ylabel(f"Loss ({SMOOTHING}-step average)")
    axis.set_title("Reconstruction plus kl_weight * KL")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_schedules(histories: dict) -> plt.Figure:
    figure, (noise_axis, kl_axis) = plt.subplots(1, 2, figsize=(12, 4.6))
    for kind, history in histories.items():
        if max(history["noise_scale"]) > 0:
            noise_axis.plot(history["noise_scale"], label=kind)
        if max(history["kl_weight"]) > 0:
            kl_axis.plot(history["kl_weight"], label=kind)
    noise_axis.set_title("noise_scale")
    kl_axis.set_title("kl_weight")
    for axis in (noise_axis, kl_axis):
        axis.set_xlabel("Step")
        axis.legend()
    figure.tight_layout()
    return figure


def run_noise(kinds: list, steps: int, kl_weight: float, entropy_weight: float, anneal: bool, seed: int) -> None:
    result = run_noise_layers(tuple(kinds), steps, seed, kl_weight, entropy_weight, anneal)
    emit_metrics(**{f"{kind}: draws on clusters": float(summary["on_clusters"]) for kind, summary in result["summaries"].items()})
    emit_figure("Where it stores the data, and what it dreams up", plot_noise_layers(result, seed),
                "Left: the data in each model's latent space, with draws from its prior in black. Right: those draws decoded "
                "(red) over the data (gray). Red between the clusters is a prior that covers ground the data never uses.")
    frame = pd.DataFrame.from_dict(result["summaries"], orient="index").rename(columns={
        "reconstruction": "reconstruction error",
        "noise_scale": "learned noise",
        "relative_noise": "noise / latent spread",
        "kl": "KL",
        "on_clusters": "prior draws on clusters",
        "smallest_cluster": "smallest cluster share",
    })
    emit_table("Autoencoders on four clusters (2-D latent)", frame.round(4))
    scales = {
        kind: model.noise_layer.scale[0] for kind, model in result["models"].items()
        if isinstance(model.noise_layer, GaussianNoiseLayer)
    }
    if scales:
        emit_table("Learned standard deviation per latent feature",
                   pd.DataFrame(scales, index=["feature 0", "feature 1"]).round(4))
    for kind, model in result["models"].items():
        if isinstance(model.noise_layer, VariationalNoiseLayer) and model.noise_layer.num_components > 1:
            prior = prior_summary(model.noise_layer)
            rows = {"weight": prior["weights"]}
            for index in range(prior["means"].shape[1]):
                rows[f"mean {index}"] = prior["means"][:, index]
                rows[f"variance {index}"] = prior["variances"][:, index]
            emit_table(f"Learned prior of '{kind}'", pd.DataFrame(rows).rename_axis("component").round(3))
    emit_figure("Training", plot_autoencoder_losses(result["histories"]))
    if anneal:
        emit_figure("Schedules", plot_schedules(result["histories"]))


def render() -> None:
    intro(
        "Why would anyone add noise to a network on purpose?",
        "Noise in the middle of a network limits how much each number can say, which spreads the data out and fills the "
        "gaps between points. That is what turns a compressor into something you can draw new samples from.",
        ["Drag the sliders: the first two sections run a layer on the spot.",
         "In the last section, only a prior with several components can land on all four clusters.",
         "An additive layer can cheat by growing the latent until its noise no longer matters."],
    )
    st.markdown(
        "A noise layer is a Network layer that adds learned randomness to a latent in training and, in eval, gets out of "
        "the way. `GaussianNoiseLayer` perturbs each feature with its own learned scale. `VariationalNoiseLayer` is the "
        "sampling half of a (GM)VAE: it reads a posterior's mean and log variance, draws a latent from it, and keeps a "
        "learned prior and the KL to it. Neither has a decoder or an encoder of its own, so they drop between any two layers."
    )

    st.header("GaussianNoiseLayer")
    st.latex(r"y = x + s\,\sigma\,\varepsilon \qquad\text{or}\qquad y = x\,(1 + s\,\sigma\,\varepsilon),"
             r"\qquad \sigma = e^{\,\mathrm{softbound}(\log\sigma)},\ \ \varepsilon \sim \mathcal{N}(0, 1)")
    st.markdown(
        "$\\sigma$ is one learned number per feature, kept in a smooth range by a bounded log. $s$ is `noise_scale`, a plain "
        "attribute meant to be moved by a `Scheduler`. The task loss only ever pushes $\\sigma$ down, so the layer adds a "
        "reward, $-w\\sum\\log\\sigma$ with `entropy_weight` $w$, to the gradient of $\\log\\sigma$. Eval returns the input."
    )
    show_gaussian_by_hand()

    st.header("VariationalNoiseLayer")
    st.latex(r"z = \mu + s\,\sigma\,\varepsilon,\qquad \mathrm{KL}(q \,\|\, p),\qquad "
             r"p(z) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(z;\ m_k,\ \mathrm{diag}\,v_k)")
    st.markdown(
        "The input is `(mean, log variance)`, so a linear layer of width $2\\times$ latent in front is the encoder's head. "
        "The prior's means, log variances and mixture logits are parameters. With one component the KL is analytic; with "
        "more it is the single-sample estimate $\\log q(z) - \\log p(z)$. `backward` adds `kl_weight` times the KL's "
        "gradient to the posterior's and the prior's. Eval returns the posterior mean."
    )
    show_variational_by_hand()

    st.header("Trained inside an autoencoder")
    st.markdown(
        "Four clusters in 2-D go through `Linear -> tanh -> Linear -> [noise layer] -> Linear -> tanh -> Linear` with a "
        "2-D latent. In the figure the left panels show each model's latents of the data (the variational prior in black) and "
        "the right ones decode draws from its prior over the data in gray. A model without a prior is decoded from the "
        "single Gaussian that best fits its latents. Four clusters need a mixture: only the four-component prior lands "
        "its draws on all of them. The learned noise is also reported relative to the spread of the latent means, because "
        "an additive layer can make its noise harmless by growing the latent."
    )
    columns = st.columns(3)
    kinds = columns[0].multiselect("Noise layers", NOISE_KINDS, default=list(NOISE_KINDS), key="nl_kinds")
    steps = int(columns[1].number_input("Training steps", 100, 5000, AUTOENCODER_STEPS, step=100, key="nl_steps"))
    seed = int(columns[2].number_input("Seed", 0, 9999, SEED, key="nl_seed"))
    columns = st.columns(3)
    kl_weight = float(columns[0].number_input("KL weight", 0.0, 2.0, KL_WEIGHT, step=0.01, key="nl_kl"))
    entropy_weight = float(columns[1].number_input("Entropy weight", 0.0, 0.2, ENTROPY_WEIGHT, step=0.005, format="%.3f", key="nl_entropy"))
    anneal = columns[2].checkbox("Anneal noise_scale and kl_weight with a Scheduler", key="nl_anneal")
    if not kinds:
        st.warning("Choose at least one noise layer.")
        return
    model_sections(
        "nl_train",
        {kind: ModelView(lambda kind=kind: build_noise_autoencoder(kind, kl_weight=kl_weight, entropy_weight=entropy_weight).network)
         for kind in kinds},
        {"The autoencoder": build_noise_autoencoder},
    )
    run_panel("nl_train", run_noise, kinds, steps, kl_weight, entropy_weight, anneal, seed)
