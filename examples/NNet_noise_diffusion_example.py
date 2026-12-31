"""
Noise layers and diffusion layers on toy problems.

Part 1, noise injection. Four 2-D clusters go through an autoencoder with a two-dimensional latent, with no noise, with
a GaussianNoiseLayer (additive and multiplicative, learned scale per feature) and with a VariationalNoiseLayer (a
learned Gaussian prior, and a four-component mixture prior). Each is scored on reconstruction, on the noise it learned,
and on how well decoded draws from its prior land on the clusters.

Part 2, SpatiallyAdaptiveNoiseSampler. Latents with a known variance per position, an exact denoiser, and a head that
reads a one-hot position. The residual head is calibrated on the squared error of the clean estimate and compared with
the true posterior variance and the gate it implies.

Part 3, diffusion layers. TimestepEmbedding, ConditionEmbedding and SpectreDiTBlock are checked directly, then a
SpectreDenoiser is trained as a rectified flow on latent sequences, class conditioned with classifier-free guidance.
The sequences are the points of a circle that turn at a class-dependent rate. They are sampled with Euler steps and with
SpatiallyAdaptiveNoiseSampler steps at several tolerances, with the sampler's head reading the denoiser's logits, the
noise level and the position.

Figures: noise_layers, sampler_calibration and diffusion, one per part.

Run: python NNet_noise_diffusion_example.py
"""

from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from example_utilities import show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers import (
    FullyConnectedLayer,
    GaussianNoiseLayer,
    SpatiallyAdaptiveNoiseSampler,
    VariationalNoiseLayer,
)
from polyergalio.models.layers.autoencoder_layers import LOG_VARIANCE_BOUND, soft_bound
from polyergalio.models.layers.basic_layers import RNG
from polyergalio.models.layers.diffusion.diffusion_layers import (
    ConditionEmbedding,
    SpectreDenoiser,
    SpectreDiTBlock,
    SpectreLatentDiffusion,
    TimestepEmbedding,
)
from polyergalio.models.layers.noise.noise_layers import complementary_error
from polyergalio.models.layers.operator_layers import PatchTokenizer
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.models.training.schedulers import Scheduler
from polyergalio.visuals.figure_utils import scatter_groups, shared_legend

SEED = 0
NOISE_KINDS = ("plain", "gaussian", "multiplicative", "variational 1", "variational 4")
CLUSTER_CENTERS = np.array([[-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5], [1.5, 1.5]])
CLUSTER_SPREAD = 0.25
AUTOENCODER_HIDDEN = 32
AUTOENCODER_STEPS = 1500
AUTOENCODER_BATCH = 128
AUTOENCODER_RATE = 3e-3
KL_WEIGHT = 0.05
ENTROPY_WEIGHT = 0.02
INITIAL_NOISE = 0.3
NUM_GENERATED = 1000

SIGMAS = (0.1, 0.3, 0.6, 1.0, 2.0)
SANI_TIMES = (0.2, 0.5, 0.8)
SANI_STEPS_TOTAL = 11
SANI_CHANNELS = 2
SANI_TOLERANCE = 0.05
SANI_TRAIN_STEPS = 600

SEQUENCE_LENGTH = 16
NUM_CLASSES = 3
RADIUS = np.sqrt(2.0)
DIFFUSION_HIDDEN = 32
DIFFUSION_DEPTH = 2
DIFFUSION_HEADS = 2
PATCH_SIZE = 2
TOTAL_STEPS = 50
DIFFUSION_STEPS = 2000
DIFFUSION_BATCH = 32
DIFFUSION_RATE = 2e-3
AVERAGE_DECAY = 0.98
NUM_TRAIN_SEQUENCES = 512
HEAD_STEPS = 300
SAMPLE_COUNT = 90
SAMPLER_STEPS = (5, 10, 25)
TOLERANCES = (0.01, 0.1, 1.0)
GUIDANCE = 2.0


@dataclass
class NoiseAutoencoder:
    """An autoencoder around one noise layer: its layers, the layer that injects the noise, and the Network."""
    kind: str
    encoder: list
    decoder: list
    noise_layer: Optional[object]
    network: Network

    def encode(self, data: NDArray, sample: bool = True) -> NDArray:
        """Latents of data, with the layer's noise when sample is True and its mean otherwise."""
        for layer in self.encoder:
            layer.train(sample)
        for layer in self.decoder:
            layer.train(sample)
        for layer in self.encoder:
            data = layer(data)
        return data

    def decode(self, latents: NDArray) -> NDArray:
        """Decoder output for latents."""
        for layer in self.decoder:
            latents = layer(latents)
        return latents


def build_noise_autoencoder(kind: str, hidden: int = AUTOENCODER_HIDDEN, latent: int = 2,
                            kl_weight: float = KL_WEIGHT, entropy_weight: float = ENTROPY_WEIGHT) -> NoiseAutoencoder:
    """
    Parameters
    ----------
    kind : one of NOISE_KINDS; "variational K" is a VariationalNoiseLayer with K prior components
    hidden : width of the encoder and decoder hidden layers
    latent : width of the latent
    kl_weight : weight of the KL term of the variational kinds
    entropy_weight : weight of the Gaussian layers' reward for keeping noise
    """
    assert kind in NOISE_KINDS or kind.startswith("variational "), f"kind must be one of {NOISE_KINDS}, got {kind!r}"
    encoder = [FullyConnectedLayer(2, hidden, "tanh")]
    if kind == "plain":
        noise_layer = None
        encoder.append(FullyConnectedLayer(hidden, latent, "linear"))
    elif kind in ("gaussian", "multiplicative"):
        noise_layer = GaussianNoiseLayer(latent, INITIAL_NOISE, multiplicative=kind == "multiplicative",
                                         entropy_weight=entropy_weight)
        encoder += [FullyConnectedLayer(hidden, latent, "linear"), noise_layer]
    else:
        noise_layer = VariationalNoiseLayer(latent, int(kind.split()[1]), kl_weight=kl_weight)
        encoder += [FullyConnectedLayer(hidden, 2 * latent, "linear"), noise_layer]
    decoder = [FullyConnectedLayer(latent, hidden, "tanh"), FullyConnectedLayer(hidden, 2, "linear", is_output=True)]
    return NoiseAutoencoder(kind, encoder, decoder, noise_layer, Network(encoder + decoder, input_shape=(2,)))


def train_autoencoder(model: NoiseAutoencoder, data: NDArray, steps: int = AUTOENCODER_STEPS,
                      batch_size: int = AUTOENCODER_BATCH, learning_rate: float = AUTOENCODER_RATE,
                      seed: int = SEED, anneal: bool = False) -> dict:
    """
    Squared reconstruction error, plus each noise layer's own term: the KL of a VariationalNoiseLayer, and for a
    GaussianNoiseLayer the entropy reward inside its gradient.

    Parameters
    ----------
    anneal : move the layer's noise_scale, and a variational layer's kl_weight, from 0 to their values along a sigmoid
        Scheduler, so the latent starts deterministic and is regularized as training goes

    Returns
    -------
    per-step "loss", "reconstruction", "kl", "kl_weight" and "noise_scale" lists
    """
    optimizer = Adam(learning_rate)
    order = np.random.default_rng(seed)
    layer = model.noise_layer
    variational = isinstance(layer, VariationalNoiseLayer)
    scheduler = None
    if anneal and layer is not None:
        parameters = {"noise_scale": ("sigmoid", 0.0, layer.noise_scale)}
        if variational:
            parameters["kl_weight"] = ("sigmoid", 0.0, layer.kl_weight)
        scheduler = Scheduler(steps, parameters)
    history = {"loss": [], "reconstruction": [], "kl": [], "kl_weight": [], "noise_scale": []}
    model.network.train()
    for step in range(steps):
        if scheduler is not None:
            scheduler.step(step)
            for name, value in scheduler.current.items():
                setattr(layer, name, value)
        batch = data[order.integers(0, len(data), batch_size)]
        model.network.zero_gradients()
        error = model.network(batch) - batch
        model.network.backward(error / len(batch))
        optimizer.step(model.network)
        reconstruction = 0.5 * float((error ** 2).sum(axis=1).mean())
        kl = layer.kl_divergence if variational else 0.0
        weight = layer.kl_weight if variational else 0.0
        history["reconstruction"].append(reconstruction)
        history["kl"].append(kl)
        history["kl_weight"].append(weight)
        history["noise_scale"].append(0.0 if layer is None else layer.noise_scale)
        history["loss"].append(reconstruction + weight * kl)
    return history


def generate_from_prior(model: NoiseAutoencoder, data: NDArray, num_samples: int,
                        rng: np.random.Generator) -> NDArray:
    """
    Decoded draws from the layer's prior. A model without one is decoded from a Gaussian with the mean and covariance
    of the data's latents, the best single Gaussian it could be given.
    """
    if isinstance(model.noise_layer, VariationalNoiseLayer):
        latents = model.noise_layer.sample_prior(num_samples)
    else:
        encoded = model.encode(data, sample=False)
        latents = rng.multivariate_normal(encoded.mean(axis=0), np.cov(encoded.T), size=num_samples)
    return model.decode(latents)


def cluster_scores(points: NDArray) -> dict:
    """
    Share of points within three spreads of a cluster center, and the smallest share any one cluster receives
    among those points.
    """
    distances = np.linalg.norm(points[:, None] - CLUSTER_CENTERS[None], axis=-1)
    nearest, close = distances.argmin(axis=1), distances.min(axis=1) < 3 * CLUSTER_SPREAD
    shares = np.bincount(nearest[close], minlength=len(CLUSTER_CENTERS)) / max(close.sum(), 1)
    return {"on_clusters": float(close.mean()), "smallest_cluster": float(shares.min())}


def prior_summary(layer: VariationalNoiseLayer) -> dict:
    """The learned prior: "weights" (K,), "means" and "variances" (K, latent)."""
    return {
        "weights": layer.mixture_weights,
        "means": layer.prior_means.copy(),
        "variances": np.exp(soft_bound(layer.prior_log_variances, LOG_VARIANCE_BOUND)),
    }


def noise_summary(model: NoiseAutoencoder, data: NDArray, rng: np.random.Generator) -> dict:
    """Reconstruction error, learned noise, and how well draws from the prior land on the clusters."""
    reconstruction = model.encode(data, sample=False)
    reconstruction = model.decode(reconstruction)
    latent_spread = float(model.encode(data, sample=False).std(axis=0).mean())
    summary = {
        "reconstruction": float(((reconstruction - data) ** 2).sum(axis=1).mean()),
        "noise_scale": None,
        "relative_noise": None,
        "kl": None,
    }
    layer = model.noise_layer
    if isinstance(layer, GaussianNoiseLayer):
        summary["noise_scale"] = float(layer.scale.mean())
        summary["relative_noise"] = summary["noise_scale"] / latent_spread
    elif isinstance(layer, VariationalNoiseLayer):
        model.encode(data, sample=True)
        summary["noise_scale"] = float(np.exp(0.5 * layer.log_variance).mean())
        summary["relative_noise"] = summary["noise_scale"] / latent_spread
        summary["kl"] = float(layer.kl_divergence)
    summary.update(cluster_scores(generate_from_prior(model, data, NUM_GENERATED, rng)))
    return summary


def run_noise_layers(kinds: tuple = NOISE_KINDS, steps: int = AUTOENCODER_STEPS, seed: int = SEED,
                     kl_weight: float = KL_WEIGHT, entropy_weight: float = ENTROPY_WEIGHT,
                     anneal: bool = False) -> dict:
    """
    Train one autoencoder per kind on the same clusters.

    Returns
    -------
    {"data", "models", "histories", "summaries"}, the last three keyed by kind
    """
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    generator = RandomDatasetGenerator(random_seed=seed + 1)
    rng = generator.rng
    data, _, _ = generator.generate(
        "clustering", num_samples=2000, centroids=CLUSTER_CENTERS, noise_scale=CLUSTER_SPREAD, verbose=False
    )
    result = {"data": data, "models": {}, "histories": {}, "summaries": {}}
    for kind in kinds:
        model = build_noise_autoencoder(kind, kl_weight=kl_weight, entropy_weight=entropy_weight)
        result["histories"][kind] = train_autoencoder(model, data, steps, seed=seed, anneal=anneal)
        result["models"][kind] = model
        result["summaries"][kind] = noise_summary(model, data, rng)
    return result


def print_noise_summary(summaries: dict) -> None:
    print(f"{'kind':16s} {'reconstruction':>14s} {'noise':>7s} {'noise/latent':>13s} {'KL':>7s} {'on clusters':>12s} "
          f"{'smallest':>9s}")
    for kind, row in summaries.items():
        noise = "-" if row["noise_scale"] is None else f"{row['noise_scale']:.3f}"
        relative = "-" if row["relative_noise"] is None else f"{row['relative_noise']:.3f}"
        kl = "-" if row["kl"] is None else f"{row['kl']:.3f}"
        print(f"{kind:16s} {row['reconstruction']:14.4f} {noise:>7s} {relative:>13s} {kl:>7s} "
              f"{row['on_clusters']:12.3f} {row['smallest_cluster']:9.3f}")


def plot_noise_layers(result: dict, seed: int = SEED) -> plt.Figure:
    """One row per model: sampled latents of the data, then decoded draws from the prior over the data."""
    kinds = list(result["models"])
    data = result["data"]
    rng = np.random.default_rng(seed + 2)
    labels = np.linalg.norm(data[:, None] - CLUSTER_CENTERS[None], axis=-1).argmin(axis=1)
    figure, axes = plt.subplots(len(kinds), 2, figsize=(12, 4.6 * len(kinds)), squeeze=False)
    for (latent_axis, data_axis), kind in zip(axes, kinds):
        model = result["models"][kind]
        latents = model.encode(data, sample=True)
        scatter_groups(latent_axis, latents, labels, "cluster")
        if isinstance(model.noise_layer, VariationalNoiseLayer):
            prior = model.noise_layer.sample_prior(400)
            latent_axis.scatter(prior[:, 0], prior[:, 1], s=8, c="black", alpha=0.25, label="prior draws")
        latent_axis.set_title(f"{kind}: latent space")
        generated = generate_from_prior(model, data, 600, rng)
        data_axis.scatter(data[:, 0], data[:, 1], s=8, c="lightgray", label="data")
        data_axis.scatter(generated[:, 0], generated[:, 1], s=8, c="tab:red", label="decoded prior draws")
        data_axis.set(xlim=(-3, 3), ylim=(-3, 3), title=f"{kind}: decoded")
    shared_legend(figure, columns=4)
    return figure


def posterior_variance(sigma: NDArray, time: float) -> NDArray:
    """Variance of x0 ~ N(0, sigma^2) given x_t = (1 - time) x0 + time eps."""
    return sigma ** 2 * time ** 2 / ((1.0 - time) ** 2 * sigma ** 2 + time ** 2)


def gate(variance: NDArray, tolerance: float) -> NDArray:
    """The sampler's gate, erfc(sqrt(tolerance / (2 variance)))."""
    return complementary_error(np.sqrt(tolerance / (2.0 * variance)))


def known_variance_batch(sigmas: NDArray, time: float, batch_size: int, rng: np.random.Generator):
    """x0, x_t and the exact denoiser's velocity, each (batch, positions, channels)."""
    scale = sigmas[None, :, None]
    clean = rng.normal(size=(batch_size, len(sigmas), SANI_CHANNELS)) * scale
    noise = rng.normal(size=clean.shape)
    noisy = (1.0 - time) * clean + time * noise
    estimate = (1.0 - time) * scale ** 2 / ((1.0 - time) ** 2 * scale ** 2 + time ** 2) * noisy
    return clean, noisy, (noisy - estimate) / time


def calibrate_known_variance(sigmas: tuple = SIGMAS, time: float = 0.5, tolerance: float = SANI_TOLERANCE,
                             steps: int = SANI_TRAIN_STEPS, seed: int = SEED, use_position: bool = True) -> dict:
    """
    Train a residual head on an exact denoiser at one noise level, reading a one-hot position, or when use_position is
    False a constant that cannot tell positions apart.

    Returns
    -------
    per-position "sigma", "true_variance", "learned_variance", "true_gate", "learned_gate" and "calibration" curve
    """
    rng = np.random.default_rng(seed)
    sigmas = np.asarray(sigmas, dtype=float)
    positions = len(sigmas)
    step = int(round(time * (SANI_STEPS_TOTAL - 1)))
    time = step / (SANI_STEPS_TOTAL - 1)
    identity = np.eye(positions) if use_position else np.ones((positions, 1))
    sampler = SpatiallyAdaptiveNoiseSampler(SANI_STEPS_TOTAL, SANI_CHANNELS, identity.shape[1], tolerance=tolerance)
    optimizer = Adam(0.05)
    features = np.broadcast_to(identity, (256, *identity.shape))
    curve = []
    for _ in range(steps):
        clean, noisy, velocity = known_variance_batch(sigmas, time, 256, rng)
        sampler(noisy, np.concatenate([velocity, features], axis=-1), np.full(256, step), clean_target=clean)
        sampler.backward(np.zeros_like(noisy))
        optimizer.step(sampler)
        curve.append(sampler.calibration_loss)
    clean, noisy, velocity = known_variance_batch(sigmas, time, 256, rng)
    sampler(noisy, np.concatenate([velocity, features], axis=-1), np.full(256, step))
    learned = sampler.uncertainty.mean(axis=(0, 2))
    true = posterior_variance(sigmas, time)
    return {"time": time, "sigma": sigmas, "true_variance": true, "learned_variance": learned,
            "true_gate": gate(true, tolerance), "learned_gate": gate(learned, tolerance), "calibration": curve,
            "tolerance": tolerance}


def run_sampler_calibration(times: tuple = SANI_TIMES, tolerance: float = SANI_TOLERANCE,
                            steps: int = SANI_TRAIN_STEPS, seed: int = SEED, use_position: bool = True) -> list:
    """calibrate_known_variance at each noise level."""
    return [calibrate_known_variance(SIGMAS, time, tolerance, steps, seed, use_position) for time in times]


def print_sampler_calibration(results: list) -> None:
    print(f"{'t':>4s} {'sigma':>6s} {'true v':>9s} {'learned v':>10s} {'true gate':>10s} {'learned gate':>13s}")
    for result in results:
        for index, sigma in enumerate(result["sigma"]):
            print(f"{result['time']:4.1f} {sigma:6.2f} {result['true_variance'][index]:9.4f} "
                  f"{result['learned_variance'][index]:10.4f} {result['true_gate'][index]:10.3f} "
                  f"{result['learned_gate'][index]:13.3f}")


def plot_sampler_calibration(results: list) -> plt.Figure:
    """Learned against true posterior variance per position, and the gate each implies."""
    figure, (variance_axis, gate_axis) = plt.subplots(1, 2, figsize=(12, 5.4))
    for result in results:
        label = f"t = {result['time']:.1f}"
        line = variance_axis.plot(result["sigma"], result["true_variance"], "-", label=f"true, {label}")[0]
        variance_axis.plot(result["sigma"], result["learned_variance"], "o", color=line.get_color(), label=f"learned, {label}")
        gate_axis.plot(result["sigma"], result["true_gate"], "-", color=line.get_color(), label=f"true, {label}")
        gate_axis.plot(result["sigma"], result["learned_gate"], "o", color=line.get_color())
    variance_axis.set_xscale("log")
    variance_axis.set_yscale("log")
    variance_axis.set_xlabel("position's sigma")
    variance_axis.set_ylabel("variance of x0 given x_t")
    variance_axis.set_title("Residual head (dots) against truth (lines)")
    gate_axis.set_xscale("log")
    gate_axis.set_xlabel("position's sigma")
    gate_axis.set_ylabel("gate")
    gate_axis.set_title(f"Gate at tolerance {results[0]['tolerance']}")
    shared_legend(figure)
    return figure


def step_bookkeeping(total_steps: int, step: int, next_step: int, tolerance, variances: NDArray) -> dict:
    """
    One sampler step on zero latents, with the head set to give each channel one of the variances, read back from the
    layer's caches.

    Parameters
    ----------
    tolerance : one value, or one per channel
    variances : (channels,), clipped to the head's range

    Returns
    -------
    "time", "earlier", "clean_weight", "posterior_variance" (scalars) and per channel "variance", "gate", "forced"
    (clean_weight^2 * variance), "gated" (gate * posterior_variance), "injected", "kept", "capped"
    """
    variances = np.clip(np.asarray(variances, dtype=float), 1e-4, 1e4)
    channels = len(variances)
    sampler = SpatiallyAdaptiveNoiseSampler(total_steps, channels, 1, tolerance=tolerance)
    sampler.variance_head.bias[...] = LOG_VARIANCE_BOUND * np.arctanh(np.log(variances) / LOG_VARIANCE_BOUND)
    sampler(np.zeros((1, 1, channels)), np.zeros((1, 1, channels + 1)), np.array([step]), np.array([next_step]))
    gate = complementary_error(sampler.reach[0, 0])
    clean_weight = float(sampler.clean_weight.ravel()[0])
    posterior = float(sampler.posterior_variance.ravel()[0])
    return {
        "time": float(sampler.time.ravel()[0]),
        "earlier": float(sampler.earlier.ravel()[0]),
        "clean_weight": clean_weight,
        "posterior_variance": posterior,
        "variance": sampler.uncertainty[0, 0],
        "gate": gate,
        "forced": clean_weight ** 2 * sampler.uncertainty[0, 0],
        "gated": gate * posterior,
        "injected": sampler.injected[0, 0],
        "kept": sampler.kept[0, 0],
        "capped": ~sampler.live[0, 0],
    }


def spectral_variances(num_bins: int, time: float, corner: float = 8.0) -> tuple[NDArray, NDArray]:
    """
    Power S_k = 1 / (1 + (k / corner)^2) of a stationary signal per frequency bin k, and the variance of a bin's
    coefficient given its noisy value at flow time t, S r / (S + r) with r = (t / (1 - t))^2.
    """
    power = 1.0 / (1.0 + (np.arange(num_bins) / corner) ** 2)
    ratio = (time / (1.0 - time)) ** 2
    return power, power * ratio / (power + ratio)


def draw_orbits(data: RandomDatasetGenerator, num_sequences: int, length: int) -> tuple[NDArray, NDArray]:
    """
    The generators' "orbit" signals, (num_sequences, length, 2) points turning around a circle of radius RADIUS at a
    rate set by their class, and the classes, (num_sequences,).
    """
    latents, classes, _ = data.generate(
        "signal", signal_task="orbit", num_samples=num_sequences, signal_length=length, num_classes=NUM_CLASSES,
        radius=RADIUS, verbose=False,
    )
    return latents, classes


def class_condition(classes: NDArray, length: int) -> NDArray:
    """One-hot class at every step, (len(classes), length, NUM_CLASSES)."""
    return np.broadcast_to(np.eye(NUM_CLASSES)[classes][:, None], (len(classes), length, NUM_CLASSES)).copy()


def inspect_diffusion_layers(length: int = SEQUENCE_LENGTH, hidden: int = DIFFUSION_HIDDEN,
                             heads: int = DIFFUSION_HEADS, seed: int = SEED) -> dict:
    """
    Direct checks of the denoiser's parts.

    Returns
    -------
    timestep embedding shape and distinctness, whether a fresh SpectreDiTBlock is the identity, the largest change in
    earlier positions when a later one is edited (causality), and whether a dropped condition equals the null vector
    """
    rng = np.random.default_rng(seed)
    embedding = TimestepEmbedding(hidden)
    levels = embedding(np.arange(TOTAL_STEPS))
    distances = np.linalg.norm(levels[:, None] - levels[None], axis=-1)

    block = SpectreDiTBlock(length, hidden, heads)
    x = rng.normal(size=(2, length, hidden))
    condition = rng.normal(size=(2, hidden))
    fresh = float(np.abs(block(x, condition) - x).max())
    block.gate_projection.weights[...] = rng.normal(size=block.gate_projection.weights.shape) * 0.5
    reference = block(x, condition)
    edited = x.copy()
    edited[:, length // 2:] += rng.normal(size=edited[:, length // 2:].shape)
    leak = float(np.abs(block(edited, condition)[:, :length // 2] - reference[:, :length // 2]).max())
    later = float(np.abs(block(edited, condition)[:, length // 2:] - reference[:, length // 2:]).max())

    conditioning = ConditionEmbedding(NUM_CLASSES, hidden)
    conditioning.null[...] = rng.normal(size=hidden)
    onehot = class_condition(np.array([0, 1]), length)
    dropped = conditioning(onehot, np.array([True, False]))
    return {
        "timestep_shape": levels.shape,
        "timestep_min_distance": float(distances[distances > 0].min()),
        "fresh_block_change": fresh,
        "earlier_positions_change": leak,
        "later_positions_change": later,
        "dropped_equals_null": bool(np.allclose(dropped[0], conditioning.null)),
        "kept_differs_from_null": bool(not np.allclose(dropped[1], conditioning.null)),
    }


def timestep_similarity(hidden: int = DIFFUSION_HIDDEN, total_steps: int = TOTAL_STEPS, seed: int = SEED):
    """A fresh TimestepEmbedding's output for every step, (total_steps, hidden), and the cosine similarity of steps."""
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    levels = TimestepEmbedding(hidden)(np.arange(total_steps))
    unit = levels / np.linalg.norm(levels, axis=1, keepdims=True)
    return levels, unit @ unit.T


def patch_demo(length: int, channels: int, patch_size: int, seed: int = SEED) -> dict:
    """
    Shapes through PatchTokenizer and its inverse, and the largest error of the round trip.

    Returns
    -------
    "input", "tokens" and "restored" shapes, "roundtrip_error", and "token_of_position" (length,)
    """
    values = np.random.default_rng(seed).normal(size=(1, length, channels))
    tokens = PatchTokenizer(patch_size)(values)
    restored = PatchTokenizer(patch_size, inverse=True)(tokens)
    return {"input": values.shape, "tokens": tokens.shape, "restored": restored.shape,
            "roundtrip_error": float(np.abs(restored - values).max()),
            "token_of_position": np.arange(length) // patch_size}


def causal_influence(length: int = SEQUENCE_LENGTH, hidden: int = DIFFUSION_HIDDEN, depth: int = DIFFUSION_DEPTH,
                     heads: int = DIFFUSION_HEADS, patch_size: int = PATCH_SIZE, seed: int = SEED) -> NDArray:
    """
    How much the output at position i moves when the input at position j is shifted, for a SpectreDenoiser with random
    weights (a fresh one outputs zeros). Entry [i, j]; zero above the diagonal blocks when attention is causal.
    """
    rng = np.random.default_rng(seed)
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    denoiser = SpectreDenoiser(length, 2, hidden, depth, heads, patch_size=patch_size)
    denoiser.output_projection.weights[...] = 0.3 * rng.normal(size=denoiser.output_projection.weights.shape)
    for block in denoiser.blocks:
        block.gate_projection.weights[...] = 0.5 * rng.normal(size=block.gate_projection.weights.shape)
    denoiser.eval()
    steps = np.array([TOTAL_STEPS // 2])
    values = rng.normal(size=(1, length, 2))
    reference = denoiser(values, steps)[0, :, :2]
    influence = np.zeros((length, length))
    for position in range(length):
        shifted = values.copy()
        shifted[:, position] += 1.0
        influence[:, position] = np.linalg.norm(denoiser(shifted, steps)[0, :, :2] - reference, axis=-1)
    return influence


def train_toy_diffusion(length: int = SEQUENCE_LENGTH, hidden: int = DIFFUSION_HIDDEN, depth: int = DIFFUSION_DEPTH,
                        heads: int = DIFFUSION_HEADS, patch_size: int = PATCH_SIZE, steps: int = DIFFUSION_STEPS,
                        batch_size: int = DIFFUSION_BATCH, learning_rate: float = DIFFUSION_RATE,
                        seed: int = SEED) -> dict:
    """
    Circle sequences, a SpectreLatentDiffusion for them and its trained denoiser.

    Returns
    -------
    "diffusion", "latents", "classes", "condition" and the "losses" per step
    """
    latents, classes = draw_orbits(RandomDatasetGenerator(random_seed=seed), NUM_TRAIN_SEQUENCES, length)
    condition = class_condition(classes, length)
    diffusion = build_diffusion(length, hidden, depth, heads, patch_size, seed=seed)
    losses = train_denoiser(diffusion, latents, condition, steps, batch_size, learning_rate, seed)
    return {"diffusion": diffusion, "latents": latents, "classes": classes, "condition": condition, "losses": losses}


def build_diffusion(length: int = SEQUENCE_LENGTH, hidden: int = DIFFUSION_HIDDEN, depth: int = DIFFUSION_DEPTH,
                    heads: int = DIFFUSION_HEADS, patch_size: int = PATCH_SIZE, total_steps: int = TOTAL_STEPS,
                    seed: int = SEED) -> SpectreLatentDiffusion:
    """A SpectreLatentDiffusion for stage 2 alone: the autoencoder parts are None, the latents are given."""
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    denoiser = SpectreDenoiser(length, 2, hidden, depth, heads, patch_size=patch_size, condition_dimension=NUM_CLASSES)
    scheduler = Scheduler(total_steps, {"time": ("linear", 0.0, 1.0)})
    return SpectreLatentDiffusion(None, None, None, None, denoiser, scheduler, None)


def train_denoiser(diffusion: SpectreLatentDiffusion, latents: NDArray, condition: NDArray,
                   steps: int = DIFFUSION_STEPS, batch_size: int = DIFFUSION_BATCH,
                   learning_rate: float = DIFFUSION_RATE, seed: int = SEED) -> list:
    """
    Rectified-flow training with the moving average of the weights, which replace the weights at the end.

    Returns
    -------
    loss per step
    """
    optimizer = Adam(learning_rate)
    order = np.random.default_rng(seed)
    losses = []
    diffusion.denoiser.train()
    for _ in range(steps):
        index = order.integers(0, len(latents), batch_size)
        diffusion.denoiser.zero_gradients()
        losses.append(diffusion.denoiser_step(latents[index], condition[index]))
        optimizer.step(diffusion.denoiser)
        diffusion.update_average(AVERAGE_DECAY)
    diffusion.denoiser.set_weights(diffusion.average_weights)
    return losses


def score_sequences(samples: NDArray, classes: NDArray) -> dict:
    """
    Treat each sequence as complex numbers. "accuracy" is the share whose strongest frequency is its class's,
    "purity" the strongest frequency's share of the spectrum's norm (1 for a clean circle), "radius_error" the mean
    relative error of the radius.
    """
    sequences = samples[..., 0] + 1j * samples[..., 1]
    spectrum = np.abs(np.fft.fft(sequences, axis=1))
    return {
        "accuracy": float((spectrum.argmax(axis=1) == classes + 1).mean()),
        "purity": float((spectrum.max(axis=1) / np.linalg.norm(spectrum, axis=1)).mean()),
        "radius_error": float(np.abs(np.abs(sequences) / RADIUS - 1.0).mean()),
    }


def variance_features(logits: NDArray, time: NDArray) -> NDArray:
    """
    Features for the sampler's head: the denoiser's variance logits, three functions of the noise level, and a one-hot
    position, (batch, length, channels + 3 + length).

    Parameters
    ----------
    logits : (batch, length, channels)
    time : (batch,) flow times in [0, 1]
    """
    batch, length, _ = logits.shape
    clock = np.stack([np.log(time + 1e-3), np.log(1.0 - time + 0.05), time], axis=-1)[:, None, :]
    return np.concatenate([logits, np.broadcast_to(clock, (batch, length, 3)),
                           np.broadcast_to(np.eye(length), (batch, length, length))], axis=-1)


def build_sampler(tolerance: float, length: int = SEQUENCE_LENGTH, channels: int = 2,
                  total_steps: int = TOTAL_STEPS) -> SpatiallyAdaptiveNoiseSampler:
    return SpatiallyAdaptiveNoiseSampler(total_steps, channels, channels + 3 + length, tolerance=tolerance)


def calibrate_sampler(diffusion: SpectreLatentDiffusion, sampler: SpatiallyAdaptiveNoiseSampler, latents: NDArray,
                      condition: NDArray, steps: int = HEAD_STEPS, batch_size: int = DIFFUSION_BATCH,
                      learning_rate: float = 0.02, seed: int = SEED) -> list:
    """Train the sampler's head on the squared error of the denoiser's clean estimate; the denoiser is not touched."""
    optimizer = Adam(learning_rate)
    order = np.random.default_rng(seed)
    total_steps = diffusion.scheduler.total_steps
    channels = diffusion.denoiser.latent_dimension
    diffusion.denoiser.eval()
    curve = []
    for _ in range(steps):
        index = order.integers(0, len(latents), batch_size)
        clean = latents[index]
        levels = order.integers(1, total_steps, batch_size)
        time = levels / (total_steps - 1)
        noisy = (1.0 - time[:, None, None]) * clean + time[:, None, None] * order.normal(size=clean.shape)
        output = diffusion.denoiser.forward(noisy, levels, condition[index], np.zeros(batch_size, dtype=bool))
        prediction = np.concatenate([output[..., :channels], variance_features(output[..., channels:], time)], axis=-1)
        sampler(noisy, prediction, levels, clean_target=clean)
        sampler.backward(np.zeros_like(clean))
        optimizer.step(sampler)
        curve.append(sampler.calibration_loss)
    diffusion.denoiser.train()
    return curve


def sample_with_sampler(diffusion: SpectreLatentDiffusion, sampler: SpatiallyAdaptiveNoiseSampler, num_samples: int,
                        condition: Optional[NDArray] = None, guidance: float = 1.0, sampler_steps: int = 25) -> dict:
    """
    The reverse loop of SpectreLatentDiffusion.sample_latents with each Euler step replaced by a sampler step.

    Returns
    -------
    "samples" (num_samples, N, C) and "injected_share", the mean over positions of injected / s^2 at each step but
    the last, which is deterministic
    """
    denoiser = diffusion.denoiser
    channels = denoiser.latent_dimension
    total_steps = diffusion.scheduler.total_steps
    denoiser.eval()
    x = RNG.standard_normal((num_samples, denoiser.latent_length, channels))
    levels = np.linspace(total_steps - 1, 0, sampler_steps + 1).astype(int)
    keep = np.zeros(num_samples, dtype=bool)
    guided = condition is not None and guidance != 1.0
    share = []
    for level, next_level in zip(levels[:-1], levels[1:]):
        steps = np.full(num_samples, level)
        output = denoiser.forward(x, steps, condition, keep)
        velocity, logits = output[..., :channels], output[..., channels:]
        if guided:
            null = denoiser.forward(x, steps, condition, ~keep)[..., :channels]
            velocity = null + guidance * (velocity - null)
        features = variance_features(logits, np.full(num_samples, level / (total_steps - 1)))
        x = sampler(x, np.concatenate([velocity, features], axis=-1), steps, np.full(num_samples, next_level))
        if next_level > 0:
            share.append(float(np.mean(sampler.injected / (next_level / (total_steps - 1)) ** 2)))
    denoiser.train()
    return {"samples": x, "injected_share": share}


def compare_samplers(diffusion: SpectreLatentDiffusion, latents: NDArray, condition: NDArray,
                     tolerances: tuple = TOLERANCES, sampler_steps: tuple = SAMPLER_STEPS, guidance: float = GUIDANCE,
                     num_samples: int = SAMPLE_COUNT, head_steps: int = HEAD_STEPS, seed: int = SEED) -> dict:
    """
    Sample the same classes with Euler steps and with sampler steps at each tolerance, at each step count. The head is
    calibrated once; the tolerance only moves the gate.

    Returns
    -------
    "rows" (method, steps, scores, injected share), "samples" keyed by (method, steps), "classes", the calibrated
    "sampler" and its calibration "curve"
    """
    RNG.bit_generator.state = np.random.default_rng(seed + 3).bit_generator.state
    classes = np.arange(num_samples) % NUM_CLASSES
    sample_condition = class_condition(classes, diffusion.denoiser.latent_length)
    sampler = build_sampler(tolerances[0], diffusion.denoiser.latent_length, diffusion.denoiser.latent_dimension,
                            diffusion.scheduler.total_steps)
    result = {"rows": [], "samples": {}, "classes": classes, "sampler": sampler, "tolerances": tolerances,
              "curve": calibrate_sampler(diffusion, sampler, latents, condition, head_steps, seed=seed)}
    for steps in sampler_steps:
        samples = diffusion.sample_latents(num_samples, sample_condition, guidance, steps)
        result["samples"]["Euler", steps] = samples
        result["rows"].append(("Euler", steps, score_sequences(samples, classes), 0.0))
    for tolerance in tolerances:
        sampler.tolerance = tolerance
        for steps in sampler_steps:
            outcome = sample_with_sampler(diffusion, sampler, num_samples, sample_condition, guidance, steps)
            result["samples"][f"SANI {tolerance}", steps] = outcome["samples"]
            result["rows"].append((f"SANI {tolerance}", steps, score_sequences(outcome["samples"], classes),
                                   float(np.mean(outcome["injected_share"]))))
    return result


def uncertainty_map(diffusion: SpectreLatentDiffusion, sampler: SpatiallyAdaptiveNoiseSampler, latents: NDArray,
                    condition: NDArray, num_levels: int = 10, num_samples: int = 128, seed: int = SEED) -> dict:
    """
    The calibrated head's variance and the denoiser's actual squared error, averaged over samples and channels, at
    evenly spaced noise levels.

    Returns
    -------
    "levels" (num_levels,) flow times, "learned" and "actual" (num_levels, N)
    """
    rng = np.random.default_rng(seed + 5)
    total_steps = diffusion.scheduler.total_steps
    channels = diffusion.denoiser.latent_dimension
    steps = np.linspace(1, total_steps - 1, num_levels).astype(int)
    index = rng.integers(0, len(latents), num_samples)
    clean = latents[index]
    noise = rng.normal(size=clean.shape)
    diffusion.denoiser.eval()
    learned, actual = [], []
    for step in steps:
        time = step / (total_steps - 1)
        noisy = (1.0 - time) * clean + time * noise
        levels = np.full(num_samples, step)
        output = diffusion.denoiser.forward(noisy, levels, condition[index], np.zeros(num_samples, dtype=bool))
        prediction = np.concatenate(
            [output[..., :channels], variance_features(output[..., channels:], np.full(num_samples, time))], axis=-1)
        sampler(noisy, prediction, levels)
        learned.append(sampler.uncertainty.mean(axis=(0, 2)))
        actual.append(((clean - (noisy - time * output[..., :channels])) ** 2).mean(axis=(0, 2)))
    diffusion.denoiser.train()
    return {"levels": steps / (total_steps - 1), "learned": np.array(learned), "actual": np.array(actual)}


def guidance_scores(diffusion: SpectreLatentDiffusion, guidances: tuple = (1.0, GUIDANCE, 4.0),
                    num_samples: int = SAMPLE_COUNT, sampler_steps: int = 25, seed: int = SEED) -> dict:
    """Euler samples at several classifier-free guidance scales, scored."""
    RNG.bit_generator.state = np.random.default_rng(seed + 4).bit_generator.state
    classes = np.arange(num_samples) % NUM_CLASSES
    condition = class_condition(classes, diffusion.denoiser.latent_length)
    return {g: score_sequences(diffusion.sample_latents(num_samples, condition, g, sampler_steps), classes)
            for g in guidances}


def print_sampler_comparison(rows: list) -> None:
    print(f"{'sampler':14s} {'steps':>5s} {'accuracy':>9s} {'purity':>7s} {'radius err':>11s} {'injected':>9s}")
    for method, steps, scores, share in rows:
        print(f"{method:14s} {steps:5d} {scores['accuracy']:9.2f} {scores['purity']:7.3f} "
              f"{scores['radius_error']:11.3f} {share:9.3f}")


def plot_diffusion(losses: list, comparison: dict, latents: NDArray, classes: NDArray,
                   uncertainty: Optional[dict] = None) -> plt.Figure:
    """
    Training loss, one generated sequence per class (first channel) for Euler and the middle tolerance, and the head's
    variance beside the denoiser's actual squared error over noise level and position.
    """
    steps = max(step for _, step in comparison["samples"])
    tolerance = comparison["tolerances"][len(comparison["tolerances"]) // 2]
    figure = plt.figure(figsize=(12, 10 if uncertainty else 7), layout="constrained")
    grid = figure.add_gridspec(3 if uncertainty else 2, NUM_CLASSES)
    loss_axis = figure.add_subplot(grid[0, :])
    window = min(20, len(losses))
    loss_axis.plot(np.convolve(losses, np.ones(window) / window, mode="valid"))
    loss_axis.set_yscale("log")
    loss_axis.set_xlabel("Step")
    loss_axis.set_ylabel("Denoiser loss")
    labels = (("Euler", steps), (f"SANI {tolerance}", steps))
    position = np.arange(latents.shape[1])
    for number in range(NUM_CLASSES):
        axis = figure.add_subplot(grid[1, number])
        axis.plot(position, latents[classes == number][0, :, 0], "k--", label="data")
        for (method, count), color in zip(labels, ("tab:blue", "tab:red")):
            samples = comparison["samples"][method, count][comparison["classes"] == number]
            axis.plot(position, samples[:3, :, 0].T, color=color, alpha=0.6, linewidth=1)
            axis.plot([], [], color=color, label=f"{method}, {count} steps")
        axis.set_title(f"class {number} (frequency {number + 1})")
        axis.legend()
    if uncertainty:
        high = uncertainty["actual"].max()
        extent = (0, latents.shape[1], uncertainty["levels"][-1], uncertainty["levels"][0])
        axes = []
        for column, (name, key) in enumerate((("Head's variance", "learned"), ("Squared error of the clean estimate", "actual"))):
            axes.append(figure.add_subplot(grid[2, column]))
            image = axes[-1].imshow(uncertainty[key], aspect="auto", extent=extent, vmin=0, vmax=high, cmap="viridis")
            axes[-1].set_title(name)
            axes[-1].set_xlabel("Position")
            axes[-1].set_ylabel("Flow time t")
        figure.colorbar(image, ax=axes, fraction=0.05)
        curve_axis = figure.add_subplot(grid[2, 2])
        curve_axis.plot(uncertainty["levels"], uncertainty["learned"].mean(axis=1), label="head's variance")
        curve_axis.plot(uncertainty["levels"], uncertainty["actual"].mean(axis=1), "--", label="squared error")
        curve_axis.set_xlabel("Flow time t")
        curve_axis.set_title("Mean over positions")
        curve_axis.legend()
    return figure


def main() -> None:
    print("== noise layers ==")
    noise = run_noise_layers()
    print_noise_summary(noise["summaries"])

    print("\n== residual head against a known variance ==")
    calibration = run_sampler_calibration()
    print_sampler_calibration(calibration)

    print("\n== diffusion layers ==")
    for name, value in inspect_diffusion_layers().items():
        print(f"{name:26s} {value}")
    trained = train_toy_diffusion()
    diffusion, latents, classes = trained["diffusion"], trained["latents"], trained["classes"]
    condition, losses = trained["condition"], trained["losses"]
    print(f"\n{diffusion.denoiser}, {diffusion.denoiser.num_parameters} parameters")
    print(f"denoiser loss {np.mean(losses[:20]):.3f} -> {np.mean(losses[-20:]):.3f}")
    print("\nguidance")
    for guidance, scores in guidance_scores(diffusion).items():
        print(f"  scale {guidance:3.1f}  accuracy {scores['accuracy']:.2f}  purity {scores['purity']:.3f}")
    print("\nsamplers")
    comparison = compare_samplers(diffusion, latents, condition)
    print_sampler_comparison(comparison["rows"])
    uncertainty = uncertainty_map(diffusion, comparison["sampler"], latents, condition)
    show_figures("noise_diffusion", {
        "noise_layers": plot_noise_layers(noise),
        "sampler_calibration": plot_sampler_calibration(calibration),
        "diffusion": plot_diffusion(losses, comparison, latents, classes, uncertainty),
    })


if __name__ == "__main__":
    main()
