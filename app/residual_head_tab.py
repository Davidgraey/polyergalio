"""Residual head tab: one SpatiallyAdaptiveNoiseSampler step by hand, the head calibrated against a known variance, and per-bin tolerance."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, run_panel, show_figure
from model_view import ModelView, model_sections
from NNet_noise_diffusion_example import (
    SANI_TIMES,
    SANI_TOLERANCE,
    SANI_TRAIN_STEPS,
    SEED,
    plot_sampler_calibration,
    run_sampler_calibration,
    spectral_variances,
    step_bookkeeping,
)
from polyergalio.models.layers import FullyConnectedLayer, SpatiallyAdaptiveNoiseSampler
from polyergalio.models.network import Network

TOLERANCES = (1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 1.0)
TOTAL_STEP_OPTIONS = (11, 21, 51, 101)
SPECTRAL_STEPS = 11
SMOOTHING = 20
STEPS = [
    ("Noisy latent", "Clean estimate"),
    ("Denoiser's velocity", "Clean estimate"),
    ("Denoiser's features", "Residual head: how unsure?"),
    ("Residual head: how unsure?", "Gate: reuse or redraw the noise"),
    ("Clean estimate", "Less noisy latent"),
    ("Gate: reuse or redraw the noise", "Less noisy latent"),
]


def sampler_network(channels: int = 2, features: int = 4) -> Network:
    """A denoiser that gives velocity and features, and the sampler that reads both."""
    net = Network(name="sampler", input_shape=(None, channels))
    encoded = net.connect(FullyConnectedLayer(channels, channels, "tanh"), net.input)
    denoised = net.connect(FullyConnectedLayer(channels, channels + features, "linear"), encoded)
    net.output = net.connect(SpatiallyAdaptiveNoiseSampler(11, channels, features, tolerance=0.1), encoded, denoised)
    return net


def show_step_by_hand() -> None:
    columns = st.columns(4)
    total = int(columns[0].select_slider("Total steps", TOTAL_STEP_OPTIONS, value=11, key="rh_total"))
    time = columns[1].slider("Flow time t", 0.1, 1.0, 0.8, 0.05, key="rh_time")
    stride = int(columns[2].slider("Steps to move", 1, 10, 1, key="rh_stride"))
    tolerance = columns[3].select_slider("Tolerance", TOLERANCES, value=0.1, key="rh_tolerance")
    step = max(2, int(round(time * (total - 1))))
    next_step = max(1, step - stride)

    columns = st.columns(3)
    names = ("sure", "undecided", "unsure")
    defaults = (-1.96, -0.69, 0.69)
    logs = [columns[index].slider(f"log10 variance, {names[index]}", -3.0, 2.0, defaults[index], 0.05, key=f"rh_variance_{index}")
            for index in range(3)]
    variances = 10.0 ** np.array(logs)
    bookkeeping = step_bookkeeping(total, step, next_step, tolerance, variances)

    limit = bookkeeping["earlier"] ** 2
    columns = st.columns(5)
    columns[0].metric("t", f"{bookkeeping['time']:.3f}")
    columns[1].metric("s", f"{bookkeeping['earlier']:.3f}")
    columns[2].metric("clean_weight", f"{bookkeeping['clean_weight']:.4f}")
    columns[3].metric("posterior variance", f"{bookkeeping['posterior_variance']:.4f}")
    columns[4].metric("s^2, the budget", f"{limit:.4f}")
    st.caption(f"Step {step} to {next_step} of {total - 1}.")

    frame = pd.DataFrame({
        "v": bookkeeping["variance"],
        "gate": bookkeeping["gate"],
        "forced: clean_weight^2 v": bookkeeping["forced"],
        "gated: gate * posterior": bookkeeping["gated"],
        "injected": bookkeeping["injected"],
        "share of s^2": bookkeeping["injected"] / limit,
        "kept": bookkeeping["kept"],
        "capped": bookkeeping["capped"],
    }, index=names)
    st.dataframe(frame.round(4))

    grid = np.logspace(-3, 2, 120)
    figure, (bar_axis, curve_axis) = plt.subplots(1, 2, figsize=(12, 5.2))
    forced, gated = np.minimum(bookkeeping["forced"], limit), bookkeeping["gated"]
    positions = np.arange(3)
    bar_axis.bar(positions, forced, label="forced: clean_weight^2 v", color="tab:blue")
    bar_axis.bar(positions, gated, bottom=forced, label="gated: gate * posterior", color="tab:orange")
    bar_axis.axhline(limit, color="black", linestyle="--", label="s^2")
    bar_axis.set_xticks(positions, names)
    bar_axis.set_ylabel("Variance injected")
    bar_axis.legend()
    for scale, style in ((0.1, ":"), (1.0, "-"), (10.0, "--")):
        curve = step_bookkeeping(total, step, next_step, tolerance * scale, grid)
        curve_axis.plot(grid, curve["injected"] / limit, style, label=f"tolerance {tolerance * scale:g}")
    curve_axis.vlines(variances, 0, 1, transform=curve_axis.get_xaxis_transform(), color="gray", linewidth=1, label="the three positions")
    curve_axis.set_xscale("log")
    curve_axis.set_xlabel("v, the head's variance")
    curve_axis.set_ylabel("injected / s^2")
    curve_axis.set_title("Share of the noise level replaced by fresh noise")
    curve_axis.legend()
    figure.tight_layout()
    show_figure(figure)


def plot_calibration_curves(results: list) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(10, 5))
    for result in results:
        curve = result["calibration"]
        line = axis.plot(np.convolve(curve, np.ones(SMOOTHING) / SMOOTHING, mode="valid"), label=f"t = {result['time']:.1f}")[0]
        optimum = np.mean(0.5 * (np.log(result["true_variance"]) + 1.0))
        axis.axhline(optimum, color=line.get_color(), linestyle=":")
    axis.plot([], [], ":", color="gray", label="at the true variance")
    axis.set_xlabel("Step")
    axis.set_ylabel("Calibration loss")
    axis.set_title("Gaussian NLL of the squared error")
    axis.legend()
    figure.tight_layout()
    return figure


def run_head(times: list, tolerance: float, steps: int, use_position: bool, seed: int) -> None:
    results = run_sampler_calibration(tuple(times), tolerance, steps, seed, use_position)
    rows = [
        {
            "t": result["time"],
            "sigma": sigma,
            "true variance": result["true_variance"][index],
            "learned variance": result["learned_variance"][index],
            "true gate": result["true_gate"][index],
            "learned gate": result["learned_gate"][index],
        }
        for result in results
        for index, sigma in enumerate(result["sigma"])
    ]
    ratio = np.array([row["learned variance"] / row["true variance"] for row in rows])
    emit_metrics(typical_learned_over_true=float(np.median(ratio)), worst=float(ratio[np.argmax(np.abs(np.log(ratio)))]))
    emit_figure("Is it unsure where it should be?", plot_sampler_calibration(results),
                "The head never sees the true variance, only how wrong the denoiser was each time. Learned and true should lie "
                "on top of each other, and so should the gates that follow from them.")
    emit_figure("Learning to be calibrated", plot_calibration_curves(results),
                "The dotted lines are the best any variance could do; a curve that reaches its line has nothing left to learn.")
    emit_table("Head against the true posterior variance", pd.DataFrame(rows).round(4))


def show_spectral_tolerance() -> None:
    columns = st.columns(5)
    bins = int(columns[0].slider("Frequency bins", 16, 128, 64, 16, key="rh_bins"))
    step = int(columns[1].slider("Step (of 10)", 1, 9, 5, key="rh_spectral_step"))
    corner = float(columns[2].slider("Spectrum corner", 2.0, 32.0, 8.0, 1.0, key="rh_corner"))
    tolerance = columns[3].select_slider("Tolerance", TOLERANCES, value=0.05, key="rh_spectral_tolerance")
    relative = columns[4].checkbox("Relative: tolerance times each bin's power", value=True, key="rh_relative")

    time = step / (SPECTRAL_STEPS - 1)
    power, variance = spectral_variances(bins, time, corner)
    scale = power if relative else 1.0
    absolute = step_bookkeeping(SPECTRAL_STEPS, step, step - 1, tolerance, variance)
    graded = step_bookkeeping(SPECTRAL_STEPS, step, step - 1, tolerance * scale, variance)
    time_domain = step_bookkeeping(SPECTRAL_STEPS, step, step - 1, tolerance, [variance.mean()])

    figure, (power_axis, gate_axis) = plt.subplots(1, 2, figsize=(12, 5.2))
    bin_index = np.arange(bins)
    power_axis.plot(bin_index, power, label="power of the signal S_k")
    power_axis.plot(bin_index, variance, label="variance of the coefficient given its noisy value")
    power_axis.set_yscale("log")
    power_axis.set_xlabel("Frequency bin")
    power_axis.legend()
    gate_axis.plot(bin_index, absolute["gate"], label=f"one tolerance {tolerance:g}")
    if relative:
        gate_axis.plot(bin_index, graded["gate"], label=f"tolerance {tolerance:g} x S_k, one per bin")
    gate_axis.axhline(time_domain["gate"][0], color="black", linestyle="--", label="time domain, the same for every sample")
    gate_axis.set_xlabel("Frequency bin")
    gate_axis.set_ylabel("gate")
    gate_axis.set_ylim(0, 1)
    gate_axis.legend()
    figure.tight_layout()
    show_figure(figure)


def render() -> None:
    intro(
        "When a denoiser is unsure, what should it do about it?",
        "A diffusion sampler can trust its own estimate of the noise or draw fresh noise. This layer decides element by "
        "element: a small head learns how uncertain the denoiser is, and uncertain elements get another roll of the dice.",
        ["Move the three variances: sure, undecided and unsure elements are treated differently in the same step.",
         "The head should be exactly as unsure as the known answer says.",
         "In frequency space, one tolerance does not fit all bins."],
    )
    st.markdown(
        "`SpatiallyAdaptiveNoiseSampler` (SANI, Lavda et al. 2026) is one reverse step of a rectified flow, $x_t \\to x_s$ "
        "with $s < t$. A deterministic Euler step reuses the denoiser's own noise estimate. SANI replaces some of that "
        "estimate with fresh noise, element by element, in proportion to how uncertain the denoiser is about that element. "
        "The uncertainty $v$ comes from a **residual head** inside the layer: a linear layer from the denoiser's features "
        "to $\\log v$, trained on the squared error of the clean estimate."
    )
    st.latex(r"\text{clean} = x_t - t\,u,\qquad \text{noise} = x_t + (1 - t)\,u \qquad (u:\ \text{velocity})")
    st.latex(r"\text{gate} = \operatorname{erfc}\!\sqrt{\tau / 2v},\qquad "
             r"\text{injected} = \min\!\big(c^2 v + \text{gate}\cdot\tilde\beta,\ s^2\big),\qquad "
             r"\text{kept} = \sqrt{s^2 - \text{injected}}")
    st.latex(r"x_s = (1 - s)\,\text{clean} + \text{kept}\cdot\text{noise} + \sqrt{\text{injected}}\;z,\qquad z \sim \mathcal{N}(0, 1)")

    st.header("One step by hand")
    st.markdown(
        "$s^2$ is the noise level the step must end at; `kept` of it comes from the denoiser's noise estimate and "
        "`injected` is fresh. Two terms are injected: the uncertainty about the clean latent carried into the mean, "
        "$c^2 v$ (always), and the sampler's own posterior noise $\\tilde\\beta$ (only as far as the gate is open). "
        "Move the three variances: a sure position keeps its noise estimate, an unsure one is re-randomized, and when the "
        "forced term alone passes $s^2$ the element is capped at a fully fresh step."
    )
    show_step_by_hand()
    model_sections(
        "rh_step",
        {"One sampler step": ModelView(lambda: SpatiallyAdaptiveNoiseSampler(11, 2, 4), STEPS)},
        classes=(SpatiallyAdaptiveNoiseSampler,),
    )

    st.header("Calibrating the head against a known variance")
    st.markdown(
        "Latents with a different standard deviation $\\sigma$ at each position, and an exact denoiser, so the true "
        "variance of the clean latent given the noisy one is known: "
        "$\\sigma^2 t^2 / ((1-t)^2\\sigma^2 + t^2)$. The head reads a one-hot position and is trained only on the squared error "
        "of the clean estimate, $\\tfrac12(\\log v + e^2/v)$. With a constant feature it cannot tell positions apart and "
        "settles on their average, which is why the features decide what the head can learn."
    )
    columns = st.columns(5)
    times = columns[0].multiselect("Flow times", [round(0.1 * k, 1) for k in range(1, 10)], default=list(SANI_TIMES), key="rh_times")
    tolerance = float(columns[1].number_input("Tolerance", 0.0001, 5.0, SANI_TOLERANCE, step=0.01, format="%.4f", key="rh_head_tolerance"))
    steps = int(columns[2].number_input("Training steps", 50, 3000, SANI_TRAIN_STEPS, step=50, key="rh_steps"))
    use_position = columns[3].checkbox("Features: one-hot position", value=True, key="rh_position")
    seed = int(columns[4].number_input("Seed", 0, 9999, SEED, key="rh_seed"))
    if not times:
        st.warning("Choose at least one flow time.")
    else:
        model_sections(
            "rh_head",
            {"The residual head": ModelView(lambda: SpatiallyAdaptiveNoiseSampler(11, 2, 4 if use_position else 1, tolerance=tolerance))},
            classes=(SpatiallyAdaptiveNoiseSampler,),
        )
        run_panel("rh_head", run_head, times, tolerance, steps, use_position, seed)

    st.header("A tolerance per channel: frequency bins")
    st.markdown(
        "`tolerance` takes one value or one per latent channel. In an orthonormal frequency basis white noise stays "
        "white, so the sampler's bookkeeping holds per bin. A stationary signal then has a different variance in every "
        "bin, while in the time domain every sample has the same one (dashed). A single absolute tolerance calls the "
        "high bins confident only because their power is small; a tolerance proportional to each bin's power $S_k$ "
        "compares the uncertainty with the bin's own scale."
    )
    show_spectral_tolerance()
    model_sections(
        "rh_spectral",
        {"One tolerance per bin": ModelView(lambda: SpatiallyAdaptiveNoiseSampler(11, 64, 1, tolerance=np.full(64, 0.1)))},
        classes=(SpatiallyAdaptiveNoiseSampler,),
    )

    st.header("In a Network")
    st.markdown(
        "The sampler takes the noisy latents and the denoiser's output, velocity then $F$ features, and keywords for the "
        "step and the calibration target. The features can be anything the denoiser exposes: its hidden layer, extra "
        "output channels, the noise level, the position. The **Diffusion layers** page uses the denoiser's variance "
        "logits, two functions of $t$ and a one-hot position."
    )
    st.code("out = net(x, timesteps=np.array([8, 4]), clean_target=x0)\n"
            "loss = mse + sampler.calibration_weight * sampler.calibration_loss", language="python")
    model_sections("rh_network", {"Denoiser and sampler": ModelView(sampler_network)}, {"The network": sampler_network})
