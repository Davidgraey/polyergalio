"""Diffusion layers tab: the denoiser's parts by hand, a trained rectified flow on toy sequences, guidance and the SANI sampler."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, run_panel, show_figure
from page_runs import keep
from model_view import ModelView, model_sections
from example_utilities import seed_layers, smooth
from NNet_noise_diffusion_example import (
    DIFFUSION_BATCH,
    DIFFUSION_DEPTH,
    DIFFUSION_HEADS,
    DIFFUSION_HIDDEN,
    DIFFUSION_RATE,
    DIFFUSION_STEPS,
    GUIDANCE,
    HEAD_STEPS,
    NUM_CLASSES,
    RADIUS,
    SAMPLE_COUNT,
    SAMPLER_STEPS,
    SEED,
    SEQUENCE_LENGTH,
    TOLERANCES,
    TOTAL_STEPS,
    build_diffusion,
    build_sampler,
    causal_influence,
    class_condition,
    compare_samplers,
    draw_orbits,
    inspect_diffusion_layers,
    patch_demo,
    score_sequences,
    timestep_similarity,
    train_toy_diffusion,
    uncertainty_map,
)
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers.diffusion.diffusion_layers import ConditionEmbedding, SpectreDiTBlock, SpectreLatentDiffusion, TimestepEmbedding
from polyergalio.models.layers.operator_layers import PatchTokenizer
from polyergalio.visuals.figure_utils import colour_scale, panel_grid, shared_legend

MODEL_KEY = "dl_model"
TOLERANCE_OPTIONS = (0.001, 0.01, 0.1, 1.0)
SAMPLER_STEP_OPTIONS = (3, 5, 10, 25, 40)
SMOOTHING = 20
NOISING_STEPS = [
    ("Clean latents x0", "Mix: (1 - t) x0 + t noise"),
    ("Gaussian noise", "Mix: (1 - t) x0 + t noise"),
    ("Noise level t", "Mix: (1 - t) x0 + t noise"),
    ("Mix: (1 - t) x0 + t noise", "Noisy latents xt"),
]
PATCH_STEPS = [
    ("Latents: length x channels", "Group neighbouring positions"),
    ("Group neighbouring positions", "Tokens: fewer and wider"),
    ("Tokens: fewer and wider", "Inverse: split them back"),
]
GUIDANCE_STEPS = [
    ("Pure noise", "Denoise with the label"),
    ("Pure noise", "Denoise without it"),
    ("Denoise with the label", "Push away from the unlabelled answer"),
    ("Denoise without it", "Push away from the unlabelled answer"),
    ("Push away from the unlabelled answer", "One Euler step, then repeat"),
    ("One Euler step, then repeat", "A sequence"),
]
PIPELINE = """\
stage 1  ids -> embedding -> encoder blocks -> SpectrePooledAttention -> y (B, N, H)
         -> VAEBlock: y -> z (B, N, C)  -> LatentExpand -> decoder blocks -> logits
stage 2  x   = standardize(z)
         x_t = (1 - t) x + t eps                       rectified flow, t in [0, 1]
         PatchTokenizer -> SpectreDenoiser -> unpatchify -> (velocity, variance logits)
sample   eps -> Euler or SANI steps -> x -> unstandardize -> VAEBlock.decode -> decoder -> logits"""


def divisors(length: int, limit: int = 8) -> list:
    return [patch for patch in range(1, limit + 1) if length % patch == 0]


def show_forward_process() -> None:
    columns = st.columns(3)
    number = int(columns[0].selectbox("Class (frequency - 1)", list(range(NUM_CLASSES)), key="dl_class"))
    length = int(columns[1].select_slider("Sequence length", (8, 16, 24, 32), value=SEQUENCE_LENGTH, key="dl_noising_length"))
    seed = int(columns[2].number_input("Seed", 0, 9999, SEED, key="dl_noising_seed"))
    data = RandomDatasetGenerator(random_seed=seed)
    latents, classes = draw_orbits(data, 200, length)
    clean = latents[classes == number][0]
    noise = data.rng.normal(size=clean.shape)
    times = (0.0, 0.25, 0.5, 0.75, 1.0)
    figure, (line_axis, circle_axis) = plt.subplots(1, 2, figsize=(12, 5))
    position = np.arange(length)
    for time in times:
        noisy = (1.0 - time) * clean + time * noise
        line_axis.plot(position, noisy[:, 0], marker="o", markersize=2, label=f"t = {time}")
        circle_axis.scatter(noisy[:, 0], noisy[:, 1], s=14, label=f"t = {time}")
    line_axis.set_xlabel("Position")
    line_axis.set_ylabel("first channel")
    circle_axis.set_aspect("equal")
    circle_axis.set_title("Both channels: a circle at t = 0, a Gaussian blob at t = 1")
    shared_legend(figure)
    show_figure(figure)


def show_timestep_embedding() -> None:
    columns = st.columns(3)
    hidden = int(columns[0].select_slider("Hidden dim", (16, 32, 64, 128), value=DIFFUSION_HIDDEN, key="dl_embedding_hidden"))
    total = int(columns[1].select_slider("Noise levels", (10, 25, 50, 100, 200), value=TOTAL_STEPS, key="dl_embedding_total"))
    seed = int(columns[2].number_input("Seed", 0, 9999, SEED, key="dl_embedding_seed"))
    levels, similarity = timestep_similarity(hidden, total, seed)
    figure, (level_axis, similarity_axis) = plt.subplots(1, 2, figsize=(12, 5))
    level_image = level_axis.imshow(levels, aspect="auto", cmap="coolwarm")
    level_axis.set_xlabel("Hidden feature")
    level_axis.set_ylabel("Timestep")
    level_axis.set_title("TimestepEmbedding output (untrained)")
    image = similarity_axis.imshow(similarity, cmap="viridis", vmin=-1, vmax=1)
    similarity_axis.set_title("Cosine similarity between timesteps")
    colour_scale(figure, level_image, level_axis, "output")
    colour_scale(figure, image, similarity_axis, "cosine similarity")
    show_figure(figure)


def show_patching() -> None:
    columns = st.columns(3)
    length = int(columns[0].select_slider("Sequence length", (8, 16, 24, 32, 64), value=SEQUENCE_LENGTH, key="dl_patch_length"))
    options = divisors(length)
    patch = int(columns[1].selectbox("Patch size", options, index=min(1, len(options) - 1), key=f"dl_patch_{length}"))
    demo = patch_demo(length, 2, patch)
    columns = st.columns(4)
    columns[0].metric("input", str(demo["input"]))
    columns[1].metric("tokens", str(demo["tokens"]))
    columns[2].metric("restored", str(demo["restored"]))
    columns[3].metric("round-trip error", f"{demo['roundtrip_error']:.1e}")
    st.caption("Position p belongs to token " + ", ".join(f"{p}: {t}" for p, t in enumerate(demo["token_of_position"][:12]))
               + (" ..." if length > 12 else ""))


def show_causality() -> None:
    columns = st.columns(4)
    length = int(columns[0].select_slider("Sequence length", (8, 16, 24, 32), value=SEQUENCE_LENGTH, key="dl_causal_length"))
    options = divisors(length)
    patch = int(columns[1].selectbox("Patch size", options, index=min(1, len(options) - 1), key=f"dl_causal_patch_{length}"))
    depth = int(columns[2].slider("Depth", 1, 4, DIFFUSION_DEPTH, key="dl_causal_depth"))
    seed = int(columns[3].number_input("Seed", 0, 9999, SEED, key="dl_causal_seed"))
    influence = causal_influence(length, DIFFUSION_HIDDEN, depth, DIFFUSION_HEADS, patch, seed)
    blocks = np.arange(length) // patch
    future = blocks[:, None] < blocks[None, :]
    figure, axis = plt.subplots(figsize=(8, 6.4))
    image = axis.imshow(influence, cmap="viridis")
    axis.set_xlabel("Shifted input position j")
    axis.set_ylabel("Output position i")
    colour_scale(figure, image, axis, "influence of j on i")
    show_figure(figure)
    checks = inspect_diffusion_layers(length, DIFFUSION_HIDDEN, DIFFUSION_HEADS, seed)
    st.metric("largest influence of a later patch on an earlier one", f"{influence[future].max():.1e}")
    st.dataframe(pd.DataFrame({"check": list(checks), "value": [str(value) for value in checks.values()]}))


def plot_loss(losses: list) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(10, 4.6))
    axis.plot(smooth(losses, SMOOTHING), label=f"{SMOOTHING}-step average")
    axis.set_yscale("log")
    axis.set_xlabel("Step")
    axis.set_ylabel("Denoiser loss")
    axis.legend()
    figure.tight_layout()
    return figure


def run_training(length: int, hidden: int, depth: int, heads: int, patch: int, steps: int, batch: int, rate: float,
                 seed: int) -> None:
    trained = train_toy_diffusion(length, hidden, depth, heads, patch, steps, batch, rate, seed)
    trained["settings"] = (length, hidden, depth, heads, patch, steps, batch, rate, seed)
    keep({MODEL_KEY: trained})
    denoiser = trained["diffusion"].denoiser
    losses = trained["losses"]
    print(f"{denoiser}, {denoiser.num_parameters} parameters")
    print(f"loss {np.mean(losses[:20]):.3f} -> {np.mean(losses[-20:]):.3f}")
    emit_metrics(loss_at_the_start=float(np.mean(losses[:20])), loss_at_the_end=float(np.mean(losses[-20:])), parameters=denoiser.num_parameters)
    emit_figure("Training", plot_loss(losses), "The loss cannot reach zero: from noise alone nobody can tell which sequence it was.")


def plot_class_sequences(axis, samples: np.ndarray, classes: np.ndarray, number: int, data: np.ndarray, color: str) -> None:
    position = np.arange(samples.shape[1])
    axis.plot(position, data[:, 0], "k--", linewidth=1.5, label="a real sequence")
    axis.plot(position, samples[classes == number][:3, :, 0].T, color=color, alpha=0.6, linewidth=1.5, label="samples")
    axis.set_title(f"class {number} (frequency {number + 1})")


def run_guidance(model: dict, scales: list, sampler_steps: int, num_samples: int, seed: int) -> None:
    diffusion = model["diffusion"]
    length = diffusion.denoiser.latent_length
    classes = np.arange(num_samples) % NUM_CLASSES
    condition = class_condition(classes, length)
    reference, reference_classes = draw_orbits(RandomDatasetGenerator(random_seed=seed), 60, length)
    figure, axes = plt.subplots(len(scales), NUM_CLASSES, figsize=(12, 3.4 * len(scales) + 0.6), squeeze=False)
    rows = {}
    for row, scale in enumerate(scales):
        seed_layers(seed + 4)
        samples = diffusion.sample_latents(num_samples, condition, scale, sampler_steps)
        rows[scale] = score_sequences(samples, classes)
        for number in range(NUM_CLASSES):
            plot_class_sequences(axes[row, number], samples, classes, number, reference[reference_classes == number][0], "tab:blue")
        axes[row, 0].set_ylabel(f"guidance {scale:g}")
    shared_legend(figure)
    emit_figure("Pushed harder toward its class", figure,
                "Dashed is a real sequence of the class, blue are samples; phases differ because each starts at random. Higher "
                "guidance makes cleaner waves, and too much makes them too large.")
    emit_table("Euler samples by guidance scale", pd.DataFrame(rows).T.rename_axis("guidance").round(3))


def plot_circles(comparison: dict, steps: int) -> plt.Figure:
    methods = [name for name, count in comparison["samples"] if count == steps]
    figure, axes = panel_grid(len(methods), columns=3, height=4.6)
    angle = np.linspace(0.0, 2.0 * np.pi, 200)
    for axis, method in zip(axes, methods):
        samples = comparison["samples"][method, steps]
        axis.plot(RADIUS * np.cos(angle), RADIUS * np.sin(angle), "k--", linewidth=1.2, label="where real points lie")
        axis.scatter(samples[..., 0].ravel(), samples[..., 1].ravel(), s=5, alpha=0.4, label="generated points")
        axis.set_aspect("equal")
        axis.set_title(f"{method}, {steps} steps")
    shared_legend(figure)
    return figure


def plot_uncertainty(comparison: dict, uncertainty: dict, length: int) -> plt.Figure:
    figure, axes = panel_grid(4, height=4.6)
    axes[0].plot(np.convolve(comparison["curve"], np.ones(SMOOTHING) / SMOOTHING, mode="valid"), label=f"{SMOOTHING}-step average")
    axes[0].legend()
    axes[0].set_title("Head's calibration loss")
    axes[0].set_xlabel("Step")
    high = uncertainty["actual"].max()
    extent = (0, length, uncertainty["levels"][-1], uncertainty["levels"][0])
    for axis, key, title in ((axes[1], "learned", "Head's variance"), (axes[2], "actual", "Squared error of the clean estimate")):
        image = axis.imshow(uncertainty[key], aspect="auto", extent=extent, vmin=0, vmax=high, cmap="viridis")
        axis.set_title(title)
        axis.set_xlabel("Position")
        axis.set_ylabel("Flow time t")
    colour_scale(figure, image, axes[1:3], "variance")
    axes[3].plot(uncertainty["levels"], uncertainty["learned"].mean(axis=1), label="head's variance")
    axes[3].plot(uncertainty["levels"], uncertainty["actual"].mean(axis=1), "--", label="squared error")
    axes[3].set_title("Mean over positions")
    axes[3].set_xlabel("Flow time t")
    axes[3].legend()
    return figure


def run_samplers(model: dict, tolerances: list, sampler_steps: list, guidance: float, head_steps: int, num_samples: int, seed: int) -> None:
    diffusion, latents, condition = model["diffusion"], model["latents"], model["condition"]
    comparison = compare_samplers(diffusion, latents, condition, tuple(tolerances), tuple(sampler_steps), guidance,
                                  num_samples, head_steps, seed)
    rows = [{"sampler": method, "steps": count, **scores, "injected share": share}
            for method, count, scores, share in comparison["rows"]]
    emit_figure("Where every generated point lands", plot_circles(comparison, max(sampler_steps)),
                "Real points lie on the dashed circle. A blurred ring means steps that were too coarse or too noisy.")
    uncertainty = uncertainty_map(diffusion, comparison["sampler"], latents, condition, seed=seed)
    emit_figure("Is the head unsure where the denoiser is wrong?", plot_uncertainty(comparison, uncertainty, diffusion.denoiser.latent_length),
                "The two maps should look alike. Both grow with the noise level, and fall along the sequence, because a "
                "causal denoiser knows more the more it has already seen.")
    emit_table("Samplers", pd.DataFrame(rows).round(3), "Injected share is the part of the noise level replaced by fresh noise, averaged over the steps.")


def render() -> None:
    intro(
        "How does noise become a sequence, step by step?",
        "Mix data with more and more noise, and train a network to say which way back. Starting from pure noise, small "
        "steps in that direction arrive at new data. A label can steer it, and guidance says how hard.",
        ["The parts can be tried before training anything: noising, step embedding, patches, causality.",
         "The influence map has nothing above its diagonal: later positions never leak into earlier ones.",
         "Train once, then compare guidance scales and samplers on the same model."],
    )
    st.markdown(
        "The diffusion layers turn a sequence of latents into a rectified-flow generator: a `SpectreDenoiser` (a DiT with "
        "causal Spectre attention) predicts the velocity from noisy latents, a timestep and an optional condition, and "
        "`SpectreLatentDiffusion` trains it, averages its weights and samples with it. Here it runs alone on toy latents; "
        "in the full model the latents are the VAE's."
    )
    st.code(PIPELINE, language="text")
    st.latex(r"x_t = (1-t)\,x_0 + t\,\varepsilon,\qquad u = \varepsilon - x_0,\qquad "
             r"\mathcal{L} = \lVert \hat u - u \rVert^2 + \lambda\,T\,\mathrm{KL}_{\text{step}}")
    st.markdown(
        "The denoiser's output is $2C$ wide: the first $C$ channels are the velocity $\\hat u$ and the last $C$ are logits "
        "that interpolate the reverse step's variance between its two bounds. That second half is trained on the "
        "variational bound only, with the small weight $\\lambda$. Sampling integrates $\\hat u$ with Euler steps from noise "
        "at $t = 1$ to data at $t = 0$."
    )

    st.header("The parts")
    st.subheader("Forward process")
    st.markdown(
        "The toy data are sequences that turn around a circle at a class-dependent rate (class $c$ turns $c+1$ times), from "
        "a random phase. Each position is a point on the circle; noising mixes it linearly toward a Gaussian."
    )
    show_forward_process()
    model_sections("dl_noising", {"Noising": ModelView(steps=NOISING_STEPS)})

    st.subheader("TimestepEmbedding")
    st.markdown(
        "An integer step becomes cosine and sine features of geometrically spaced frequencies, then a two-layer MLP with "
        "SiLU. The vector conditions every block. Neighboring steps stay similar and distant ones differ."
    )
    show_timestep_embedding()
    model_sections("dl_embedding", {"TimestepEmbedding": ModelView(lambda: TimestepEmbedding(DIFFUSION_HIDDEN))},
                   classes=(TimestepEmbedding,))

    st.subheader("PatchTokenizer")
    st.markdown(
        "`patch_size` consecutive latent steps become one token of width `patch_size * C`, the attention runs over tokens, "
        "and the inverse splits them back. A patch is denoised as a whole, so causality is per patch."
    )
    show_patching()
    model_sections("dl_patching", {"PatchTokenizer": ModelView(lambda: PatchTokenizer(2), PATCH_STEPS)}, classes=(PatchTokenizer,))

    st.subheader("SpectreDiTBlock and causality")
    st.latex(r"x \leftarrow x + g_a(c)\cdot \mathrm{Attention}(\mathrm{adaLN}_a(x, c)),\qquad "
             r"x \leftarrow x + g_f(c)\cdot \mathrm{FC}(\mathrm{adaLN}_f(x, c))")
    st.markdown(
        "The gates $g$ are a zero-initialized projection of the condition $c$, so a fresh block is the identity and a fresh "
        "denoiser outputs zeros. Attention is the only layer that mixes positions, and it is causal. The map shows how much "
        "each output position moves when one input position is shifted (random weights, since a fresh denoiser outputs "
        "zeros). It is block lower-triangular, one block per patch. `ConditionEmbedding` replaces a dropped sample's "
        "condition with a learned null vector, which is what classifier-free guidance needs."
    )
    show_causality()
    model_sections(
        "dl_block",
        {"SpectreDiTBlock": ModelView(lambda: SpectreDiTBlock(SEQUENCE_LENGTH, DIFFUSION_HIDDEN, DIFFUSION_HEADS)),
         "ConditionEmbedding": ModelView(lambda: ConditionEmbedding(NUM_CLASSES, DIFFUSION_HIDDEN))},
        classes=(SpectreDiTBlock, ConditionEmbedding),
    )

    st.header("Train a denoiser")
    st.markdown(
        "`SpectreLatentDiffusion.denoiser_step` draws a step per sequence, noises the latents, and trains the velocity "
        "plus the variance logits; the condition is dropped for 10% of samples. The moving average of the weights replaces "
        "them at the end, which is what samples with. The trained model stays in the session for the sections below."
    )
    columns = st.columns(5)
    length = int(columns[0].select_slider("Sequence length", (8, 16, 24, 32), value=SEQUENCE_LENGTH, key="dl_length"))
    hidden = int(columns[1].select_slider("Hidden dim", (16, 24, 32, 48, 64), value=DIFFUSION_HIDDEN, key="dl_hidden"))
    depth = int(columns[2].slider("Depth", 1, 4, DIFFUSION_DEPTH, key="dl_depth"))
    heads = int(columns[3].slider("Heads", 1, 8, DIFFUSION_HEADS, key="dl_heads"))
    options = divisors(length)
    patch = int(columns[4].selectbox("Patch size", options, index=min(1, len(options) - 1), key=f"dl_patch_train_{length}"))
    columns = st.columns(4)
    steps = int(columns[0].number_input("Training steps", 100, 6000, DIFFUSION_STEPS, step=100, key="dl_steps"))
    batch = int(columns[1].number_input("Batch size", 8, 128, DIFFUSION_BATCH, step=8, key="dl_batch"))
    rate = float(columns[2].number_input("Learning rate", 0.0001, 0.05, DIFFUSION_RATE, step=0.0005, format="%.4f", key="dl_rate"))
    seed = int(columns[3].number_input("Seed", 0, 9999, SEED, key="dl_seed"))
    if hidden % heads or hidden % 2:
        st.warning("Hidden dim must be even and divisible by the head count.")
        return
    model_sections(
        "dl_train",
        {"SpectreDenoiser": ModelView(lambda: build_diffusion(length, hidden, depth, heads, patch, seed=seed).denoiser)},
        {"The denoiser and its diffusion": build_diffusion},
    )
    run_panel("dl_train", run_training, length, hidden, depth, heads, patch, steps, batch, rate, seed, label="Train")

    model = st.session_state.get(MODEL_KEY)
    if model is None:
        st.info("Train a denoiser to sample from it.")
        return
    names = ("length", "hidden", "depth", "heads", "patch", "steps", "batch", "rate", "seed")
    st.caption("Trained with " + ", ".join(f"{name} {value}" for name, value in zip(names, model["settings"])))
    if model["settings"] != (length, hidden, depth, heads, patch, steps, batch, rate, seed):
        st.caption("The settings above differ from the trained model's; press Train to apply them.")

    st.header("Sampling and guidance")
    st.markdown(
        "Each sequence is scored by whether its strongest frequency is its class's (accuracy), that frequency's share of "
        "the spectrum's norm (purity, 1 for a clean circle) and the radius error. With classifier-free guidance $w$ the "
        "velocity is $u_\\varnothing + w\\,(u_c - u_\\varnothing)$: the conditioned prediction pushed away from the null one."
    )
    columns = st.columns(4)
    scales = columns[0].multiselect("Guidance scales", [1.0, 1.5, 2.0, 3.0, 4.0, 6.0], default=[1.0, 2.0, 4.0], key="dl_scales")
    guidance_steps = int(columns[1].select_slider("Euler steps", SAMPLER_STEP_OPTIONS, value=25, key="dl_guidance_steps"))
    guidance_count = int(columns[2].number_input("Samples", 12, 300, SAMPLE_COUNT, step=12, key="dl_guidance_count"))
    guidance_seed = int(columns[3].number_input("Seed", 0, 9999, SEED, key="dl_guidance_seed"))
    model_sections("dl_guidance", {"Guided sampling": ModelView(steps=GUIDANCE_STEPS)}, classes=(SpectreLatentDiffusion,))
    if scales:
        run_panel("dl_guidance", run_guidance, model, scales, guidance_steps, guidance_count, guidance_seed, label="Sample")
    else:
        st.warning("Choose at least one guidance scale.")

    st.header("SANI steps instead of Euler steps")
    st.markdown(
        "`SpatiallyAdaptiveNoiseSampler` replaces each Euler step. Its residual head is first calibrated on the frozen "
        "denoiser's own squared error, reading the denoiser's variance logits, three functions of $t$ and a one-hot "
        "position. The tolerance then sets how much fresh noise goes back in: a small one injects more. The circles show "
        "where every generated point lands (dashed: the data's circle). The maps compare the head's variance with the "
        "actual squared error: both grow with $t$ and, because the denoiser is causal, fall along the sequence."
    )
    columns = st.columns(5)
    tolerances = columns[0].multiselect("Tolerances", TOLERANCE_OPTIONS, default=list(TOLERANCES), key="dl_tolerances")
    sampler_steps = columns[1].multiselect("Steps", SAMPLER_STEP_OPTIONS, default=list(SAMPLER_STEPS), key="dl_sampler_steps")
    guidance = float(columns[2].number_input("Guidance", 1.0, 8.0, GUIDANCE, step=0.5, key="dl_sampler_guidance"))
    head_steps = int(columns[3].number_input("Head calibration steps", 50, 2000, HEAD_STEPS, step=50, key="dl_head_steps"))
    sampler_count = int(columns[4].number_input("Samples", 12, 300, SAMPLE_COUNT, step=12, key="dl_sampler_count"))
    model_sections(
        "dl_samplers",
        {"The sampler and its head": ModelView(lambda: build_sampler(TOLERANCES[0], model["settings"][0]))},
        {"The sampler": build_sampler},
    )
    if tolerances and sampler_steps:
        run_panel("dl_samplers", run_samplers, model, tolerances, sampler_steps, guidance, head_steps, sampler_count, SEED, label="Compare samplers")
    else:
        st.warning("Choose at least one tolerance and one step count.")
