"""
Toy world model with a transformer diffusion dynamics, after Dreamer 4 (Hafner et al. 2025) and DiT (Peebles & Xie 2023).

The vehicles are the generators' "world" task, as in world_model_toy_example.py. Where that example fits a mixture
density head to the next latent, here a SpectreDenoiser (a DiT with causal Spectre attention) denoises a window of latent frames
under Dreamer 4's recipe:
    tokenizer     frames to latents through a tanh bottleneck with noise injection, trained first and frozen
    shortcut      the denoiser takes the signal level and the step size of every frame, and learns the endpoint of a
                  step of that size, so a frame is generated in a few steps
    forcing       every frame of a window has its own signal level and step size; in half the windows the frames
                  before a random cut sit at the context level, the pattern dreaming feeds the model
    x-prediction  the first channels of the denoiser output are the clean latent, with a ramp weight on the loss
    conditioning  per frame: the action taken before it, a one-hot signal level and a one-hot step size, through
                  ConditionEmbedding into the adaLN-Zero blocks
    dreaming      frames are generated one at a time, each from noise in a few steps, with the earlier frames lightly
                  noised so small errors in them do not accumulate

The signal level tau runs from 0 (pure noise) to 1 (clean), as in the paper.

Figures
    overview : training loss, held-out error by dreamed step, and one episode's dreams
    denoising : one next frame taking shape, from noise to vehicles, with 1, 4 and 8 steps

Run: python world_model_diffusion_toy_example.py
"""
import copy
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_configs import WorldConfig
from polyergalio.generators.generator_constants import VehicleAction, VehicleFeature
from polyergalio.generators.toy_world import vehicle_positions
from polyergalio.models.layers import FullyConnectedLayer, GaussianNoiseLayer
from polyergalio.models.layers.diffusion.diffusion_layers import SpectreDenoiser
from polyergalio.models.utilities import blend_weights
from polyergalio.models.model_loss import MSELoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam

SEED = 0

# ------------- run
READOUT_EVERY = 250

# ------------- simulation: the "world" task, at the generator's own settings
NUM_VEHICLES = WorldConfig.num_vehicles
EPISODE_LENGTH = WorldConfig.episode_length
DATA_DIMENSION = len(VehicleFeature)
ACTION_DIMENSION = len(VehicleAction)
NUM_TRAIN_EPISODES = 1000
NUM_HELD_OUT_EPISODES = 500

# ------------- tokenizer: FullyConnectedLayer autoencoder with a tanh readout and a GaussianNoiseLayer
INPUT_DIMENSION = NUM_VEHICLES * DATA_DIMENSION
LATENT_DIMENSION = 16
TOKENIZER_HIDDEN_DIMENSION = 128
INITIAL_SCALE = 0.05
ENTROPY_WEIGHT = 1e-4
TOKENIZER_TRAIN_STEPS = 4000
TOKENIZER_LEARNING_RATE = 1e-3
TOKENIZER_BATCH_SIZE = 256

# ------------- dynamics: SpectreDenoiser and its shortcut forcing training
LATENT_LENGTH = 16
HIDDEN_DIMENSION = 64
DEPTH = 4
NUM_HEADS = 2
MAX_SAMPLING_STEPS = 8
RAMP_FLOOR = 0.1
RAMP_SLOPE = 0.9
DYNAMICS_TRAIN_STEPS = 3000
DYNAMICS_LEARNING_RATE = 1e-3
DYNAMICS_BATCH_SIZE = 64
AVERAGE_DECAY = 0.99
ROLLOUT_SHARE = 0.5

# ------------- dreaming
PROMPT_LENGTH = 12
HORIZON = 50
SAMPLING_STEPS = 4
CONTEXT_NOISE_STEPS = 1
NUM_EVAL_EPISODES = 64
NUM_DREAMS = 5

NUM_STEP_SIZES = MAX_SAMPLING_STEPS.bit_length()
CONDITION_DIMENSION = ACTION_DIMENSION + MAX_SAMPLING_STEPS + NUM_STEP_SIZES
CONTEXT_LEVEL = MAX_SAMPLING_STEPS - CONTEXT_NOISE_STEPS


def build_tokenizer() -> Network:
    """
    Autoencoder that reads the latents out with a linear projection and a tanh, as the Dreamer 4 tokenizer does. The
    encoder is kept to that single layer so that motion stays close to linear in the latents.
    """
    return Network([
        FullyConnectedLayer(INPUT_DIMENSION, LATENT_DIMENSION, "tanh"),
        GaussianNoiseLayer(LATENT_DIMENSION, initial_scale=INITIAL_SCALE, entropy_weight=ENTROPY_WEIGHT),
        FullyConnectedLayer(LATENT_DIMENSION, TOKENIZER_HIDDEN_DIMENSION, "swish"),
        FullyConnectedLayer(TOKENIZER_HIDDEN_DIMENSION, INPUT_DIMENSION, "linear", is_output=True),
    ], name="tokenizer")


def train_tokenizer(tokenizer: Network, frames: NDArray) -> None:
    """Fit the tokenizer on single frames by mean squared error, with noise on the bottleneck."""
    optimizer = Adam(TOKENIZER_LEARNING_RATE)
    order = np.random.default_rng(SEED)
    flat = frames.reshape(-1, frames.shape[-1])
    loss = MSELoss()
    tokenizer.train()

    for step in range(TOKENIZER_TRAIN_STEPS):
        batch = flat[order.integers(0, len(flat), TOKENIZER_BATCH_SIZE)]
        tokenizer.zero_gradients()
        error = loss(tokenizer(batch), batch)
        tokenizer.backward(loss.backward())
        optimizer.step(tokenizer)
        if step % READOUT_EVERY == 0 or step == TOKENIZER_TRAIN_STEPS - 1:
            noise = tokenizer.layers[1]
            print(f"tokenizer step {step:5d}  mse {error:.5f}  noise scale {np.exp(noise.log_scale).mean():.3f}")


def encode(tokenizer: Network, frames: NDArray) -> NDArray:
    """(..., LATENT_DIMENSION) deterministic latents of frames of any leading shape."""
    tokenizer.eval()
    flat = frames.reshape(-1, frames.shape[-1])
    latents = tokenizer.layers[0](flat)
    return latents.reshape(*frames.shape[:-1], -1)


def decode(tokenizer: Network, latents: NDArray) -> NDArray:
    """Frames from latents of any leading shape."""
    tokenizer.eval()
    flat = latents.reshape(-1, latents.shape[-1])
    frames = tokenizer.layers[3](tokenizer.layers[2](flat))
    return frames.reshape(*latents.shape[:-1], -1)


def actions_before_frames(actions: NDArray) -> NDArray:
    """(episodes, length, ACTION_DIMENSION) action taken before each frame, zeros before the first."""
    return np.concatenate([np.zeros_like(actions[:, :1]), actions[:, :-1]], axis=1)


def denoise(denoiser: SpectreDenoiser, noisy: NDArray, actions: NDArray, levels: NDArray, strides: NDArray) -> NDArray:
    """
    Parameters
    ----------
    noisy : (batch, LATENT_LENGTH, LATENT_DIMENSION) frames at their own signal levels
    actions : (batch, LATENT_LENGTH, ACTION_DIMENSION) action taken before each frame
    levels : (batch, LATENT_LENGTH) integers m below MAX_SAMPLING_STEPS, the signal level being m / MAX_SAMPLING_STEPS
    strides : (batch, LATENT_LENGTH) powers of two up to MAX_SAMPLING_STEPS, the step size being stride / MAX_SAMPLING_STEPS

    Returns
    -------
    (batch, LATENT_LENGTH, 2 * LATENT_DIMENSION), the clean latents then the variance logits, which are unused here
    """
    condition = np.concatenate([
        actions,
        np.eye(MAX_SAMPLING_STEPS)[levels],
        np.eye(NUM_STEP_SIZES)[np.log2(strides).astype(int)],
    ], axis=-1)
    return denoiser.forward(noisy, np.zeros(len(noisy), dtype=int), condition)


def build_denoiser() -> SpectreDenoiser:
    """Causal DiT over one token per frame."""
    return SpectreDenoiser(LATENT_LENGTH, LATENT_DIMENSION, HIDDEN_DIMENSION, DEPTH, NUM_HEADS,
                           condition_dimension=CONDITION_DIMENSION)


def shortcut_forcing_step(denoiser: SpectreDenoiser, clean: NDArray, actions: NDArray,
                          rng: np.random.Generator) -> tuple[float, NDArray]:
    """
    One step of Dreamer 4's objective on a batch of windows: every frame gets its own step size and signal level.
    In a share of the windows the frames before a random cut are held at the context level, the pattern dreaming
    feeds the model.
    The finest step size regresses the clean latent. A larger one regresses the clean latent implied by two
    half-size steps, taken with the denoiser itself and held constant. Both are in x-space with the ramp weight.

    Parameters
    ----------
    clean : (batch, LATENT_LENGTH, LATENT_DIMENSION) standardized latents
    actions : (batch, LATENT_LENGTH, ACTION_DIMENSION) action taken before each frame

    Returns
    -------
    the weighted loss, and its mean for each step size
    """
    batch, length, channels = clean.shape
    rollout = rng.random(batch) < ROLLOUT_SHARE
    context = rollout[:, None] & (np.arange(length) < rng.integers(1, length, batch)[:, None])
    size_index = np.where(context, 0, rng.integers(0, NUM_STEP_SIZES, (batch, length)))
    strides = 2 ** size_index
    levels = np.where(context, CONTEXT_LEVEL, strides * rng.integers(0, MAX_SAMPLING_STEPS // strides))
    signal = (levels / MAX_SAMPLING_STEPS)[..., None]
    step = (strides / MAX_SAMPLING_STEPS)[..., None]
    noisy = (1.0 - signal) * rng.standard_normal(clean.shape) + signal * clean

    bootstrapped = (strides > 1)[..., None]
    half = np.where(bootstrapped[..., 0], strides // 2, 1)
    half_step = np.where(bootstrapped, step / 2.0, 0.0)
    denoiser.eval()
    first = denoise(denoiser, noisy, actions, levels, half)[..., :channels]
    first_slope = (first - noisy) / (1.0 - signal)
    middle = noisy + first_slope * half_step
    second = denoise(denoiser, middle, actions, np.where(bootstrapped[..., 0], levels + half, levels), half)[..., :channels]
    second_slope = (second - middle) / (1.0 - signal - half_step)
    denoiser.train()
    target = np.where(bootstrapped, noisy + (1.0 - signal) * (first_slope + second_slope) / 2.0, clean)

    prediction = denoise(denoiser, noisy, actions, levels, strides)
    error = prediction[..., :channels] - target
    weighted = (RAMP_SLOPE * signal + RAMP_FLOOR) * error ** 2
    gradient = np.zeros_like(prediction)
    gradient[..., :channels] = 2.0 * (RAMP_SLOPE * signal + RAMP_FLOOR) * error / error.size
    denoiser.zero_gradients()
    denoiser.backward(gradient)

    per_frame = weighted.mean(axis=-1).ravel()
    counts = np.bincount(size_index.ravel(), minlength=NUM_STEP_SIZES)
    per_size = np.bincount(size_index.ravel(), weights=per_frame, minlength=NUM_STEP_SIZES) / np.maximum(counts, 1)
    return float(weighted.mean()), per_size


def train_dynamics(denoiser: SpectreDenoiser, latents: NDArray, actions: NDArray) -> list[float]:
    """
    Fit shortcut forcing on random windows of the stored latents, then swap in the moving average of the weights.

    Parameters
    ----------
    latents : (episodes, EPISODE_LENGTH, LATENT_DIMENSION) standardized
    actions : (episodes, EPISODE_LENGTH, ACTION_DIMENSION) action taken before each frame

    Returns
    -------
    the loss history
    """
    optimizer = Adam(DYNAMICS_LEARNING_RATE)
    order = np.random.default_rng(SEED + 1)
    window = np.arange(LATENT_LENGTH)
    average = copy.deepcopy(denoiser.get_weights())
    history, sizes = [], []

    denoiser.train()
    for step in range(1, DYNAMICS_TRAIN_STEPS + 1):
        episode = order.integers(0, len(latents), DYNAMICS_BATCH_SIZE)[:, None]
        start = order.integers(0, EPISODE_LENGTH - LATENT_LENGTH + 1, DYNAMICS_BATCH_SIZE)[:, None]
        loss, per_size = shortcut_forcing_step(denoiser, latents[episode, start + window],
                                               actions[episode, start + window], order)
        optimizer.step(denoiser)
        blend_weights(average, denoiser.get_weights(), AVERAGE_DECAY)
        history.append(loss)
        sizes.append(per_size)
        if step % READOUT_EVERY == 0:
            by_size = " ".join(f"{value:.4f}" for value in np.mean(sizes[-READOUT_EVERY:], axis=0))
            print(f"dynamics step {step:5d}  loss {np.mean(history[-READOUT_EVERY:]):.4f}  by step size (1/{MAX_SAMPLING_STEPS} up to 1) {by_size}")

    denoiser.set_weights(average)
    return history


def generate_frame(denoiser: SpectreDenoiser, window: NDArray, actions: NDArray, position: int, steps: int,
                   rng: np.random.Generator, trace: Optional[list] = None) -> NDArray:
    """
    Denoise one frame from pure noise in a few shortcut steps, after the lightly noised frames before it.

    Parameters
    ----------
    window : (batch, LATENT_LENGTH, LATENT_DIMENSION) with the context in the positions before `position`
    actions : (batch, LATENT_LENGTH, ACTION_DIMENSION) action taken before each frame
    position : index of the frame to generate
    steps : number of sampling steps, a power of two up to MAX_SAMPLING_STEPS
    trace : a list that receives the frame before the first step and after each one

    Returns
    -------
    (batch, LATENT_DIMENSION)
    """
    batch, _, channels = window.shape
    stride = MAX_SAMPLING_STEPS // steps
    context_signal = CONTEXT_LEVEL / MAX_SAMPLING_STEPS
    inputs = (1.0 - context_signal) * rng.standard_normal(window.shape) + context_signal * window
    inputs[:, position:] = 0.0
    levels = np.full((batch, LATENT_LENGTH), CONTEXT_LEVEL)
    strides = np.ones((batch, LATENT_LENGTH), dtype=int)
    strides[:, position] = stride

    frame = rng.standard_normal((batch, channels))
    trace = [] if trace is None else trace
    trace.append(frame)
    for step in range(steps):
        level = step * stride
        inputs[:, position] = frame
        levels[:, position] = level
        clean = denoise(denoiser, inputs, actions, levels, strides)[:, position, :channels]
        frame = frame + (clean - frame) * (stride / MAX_SAMPLING_STEPS) / (1.0 - level / MAX_SAMPLING_STEPS)
        trace.append(frame)
    return frame


def dream(denoiser: SpectreDenoiser, prompt: NDArray, actions: NDArray, steps: int, rng: np.random.Generator) -> NDArray:
    """
    Generate HORIZON frames after a prompt of real latents, one frame at a time, each conditioned on the last
    LATENT_LENGTH - 1 frames before it, real or generated, and on the replayed ego actions.

    Parameters
    ----------
    prompt : (batch, PROMPT_LENGTH, LATENT_DIMENSION) standardized
    actions : (batch, PROMPT_LENGTH + HORIZON, ACTION_DIMENSION) action taken before each frame
    steps : sampling steps per frame

    Returns
    -------
    (batch, HORIZON, LATENT_DIMENSION)
    """
    batch, _, channels = prompt.shape
    total = PROMPT_LENGTH + HORIZON
    history = np.zeros((batch, total, channels))
    history[:, :PROMPT_LENGTH] = prompt
    for position in range(PROMPT_LENGTH, total):
        start = max(0, position - LATENT_LENGTH + 1)
        window = np.zeros((batch, LATENT_LENGTH, channels))
        window[:, :position - start] = history[:, start:position]
        history[:, position] = generate_frame(denoiser, window, actions[:, start:start + LATENT_LENGTH],
                                              position - start, steps, rng)
    return history[:, PROMPT_LENGTH:]


def plot_denoising(denoiser: SpectreDenoiser, picture: Callable, prompt: NDArray, actions: NDArray, truth: NDArray,
                   rng: np.random.Generator, draws: int = 60) -> Figure:
    """
    Many draws of the frame after a prompt, at every sampling step, decoded to where each vehicle is.

    Parameters
    ----------
    picture : standardized latents to frames
    prompt : (1, PROMPT_LENGTH, LATENT_DIMENSION)
    actions : (1, at least LATENT_LENGTH, ACTION_DIMENSION) action taken before each frame
    truth : (vehicles, 2) where the vehicles really were
    """
    window = np.zeros((draws, LATENT_LENGTH, LATENT_DIMENSION))
    window[:, :PROMPT_LENGTH] = prompt
    repeated = np.repeat(actions[:, :LATENT_LENGTH], draws, axis=0)
    schedules = (1, SAMPLING_STEPS, MAX_SAMPLING_STEPS)
    columns = SAMPLING_STEPS + 1
    figure, axes = plt.subplots(len(schedules), columns, figsize=(2.5 * columns, 2.7 * len(schedules)))
    for row, steps in zip(axes, schedules):
        trace = []
        generate_frame(denoiser, window, repeated, PROMPT_LENGTH, steps, rng, trace)
        shown = np.unique(np.linspace(0, steps, columns).round().astype(int))
        for axis in row:
            axis.axis("off")
        for axis, step in zip(row, shown):
            axis.axis("on")
            positions = vehicle_positions(picture(trace[step]))
            for vehicle in range(NUM_VEHICLES):
                axis.scatter(*positions[:, vehicle].T, s=6, color=f"C{vehicle}", alpha=0.6)
                axis.scatter(*truth[vehicle], marker="x", s=60, color=f"C{vehicle}")
            axis.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", title=f"step {step} of {steps}")
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle(f"{draws} draws of the next frame taking shape; crosses are where the vehicles went")
    figure.tight_layout()
    return figure


def main():
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    rng = data.rng
    train_frames, train_actions, _ = data.generate("world", num_samples=NUM_TRAIN_EPISODES)
    held_frames, held_actions, _ = data.generate("world", num_samples=NUM_HELD_OUT_EPISODES)

    tokenizer = build_tokenizer()
    print("built tokenizer: ", tokenizer)
    train_tokenizer(tokenizer, train_frames)

    train_latents = encode(tokenizer, train_frames)
    held_latents = encode(tokenizer, held_frames)
    center, scale = train_latents.mean(axis=(0, 1)), train_latents.std(axis=(0, 1)) + 1e-6
    train_latents, held_latents = (train_latents - center) / scale, (held_latents - center) / scale
    held_reconstruction = decode(tokenizer, held_latents * scale + center)
    print(f"held-out position error through the tokenizer alone: "
          f"{np.abs(vehicle_positions(held_reconstruction) - vehicle_positions(held_frames)).mean():.4f}")

    denoiser = build_denoiser()
    print(denoiser, f"\n{denoiser.num_parameters} dynamics parameters\n")
    history = train_dynamics(denoiser, train_latents, actions_before_frames(train_actions))
    denoiser.eval()

    end = PROMPT_LENGTH + HORIZON
    count = NUM_EVAL_EPISODES
    truth = vehicle_positions(held_frames[:count, PROMPT_LENGTH:end])
    last = vehicle_positions(held_frames[:count, PROMPT_LENGTH - 2:PROMPT_LENGTH])
    ticks = np.arange(1, HORIZON + 1)[None, :, None, None]
    forecasts = {
        "hold last frame": np.repeat(last[:, 1:], HORIZON, axis=1),
        "constant velocity": last[:, 1:] + (last[:, 1] - last[:, 0])[:, None] * ticks,
    }
    errors = {label: np.linalg.norm(forecast - truth, axis=-1).mean(axis=0) for label, forecast in forecasts.items()}

    roundtrip = decode(tokenizer, held_latents[:count, PROMPT_LENGTH:end] * scale + center)
    errors["tokenizer only"] = np.linalg.norm(vehicle_positions(roundtrip) - truth, axis=-1).mean(axis=0)

    scenarios = (
        (f"dream, {SAMPLING_STEPS} steps", SAMPLING_STEPS, 0),
        ("dream, 1 step", 1, 0),
        (f"dream, {MAX_SAMPLING_STEPS} steps", MAX_SAMPLING_STEPS, 0),
        (f"dream, {SAMPLING_STEPS} steps, wrong actions", SAMPLING_STEPS, 1),
    )
    for label, steps, action_shift in scenarios:
        actions = actions_before_frames(np.roll(held_actions[:count], action_shift, axis=0))
        dreamed = dream(denoiser, held_latents[:count, :PROMPT_LENGTH], actions, steps, rng)
        frames = decode(tokenizer, dreamed * scale + center)
        errors[label] = np.linalg.norm(vehicle_positions(frames) - truth, axis=-1).mean(axis=0)

    reported = (1, 5, 10, HORIZON)
    print("\nmean position error over the first n dreamed steps")
    print(f"  {'':40s}" + "".join(f"{f'n={upto}':>8s}" for upto in reported))
    for label, error in errors.items():
        for name, part in (("ego", error[:, 0]), ("drifters", error[:, 1:].mean(axis=1))):
            print(f"  {label + ', ' + name:40s}" + "".join(f"{part[:upto].mean():8.3f}" for upto in reported))

    episode = 0
    repeated = lambda values: np.repeat(values[episode:episode + 1], NUM_DREAMS, axis=0)
    own_actions = actions_before_frames(held_actions)
    dreamed = dream(denoiser, repeated(held_latents[:, :PROMPT_LENGTH]), repeated(own_actions), SAMPLING_STEPS, rng)
    dreams = vehicle_positions(decode(tokenizer, dreamed * scale + center))
    path = vehicle_positions(held_frames[episode])

    figure, (curve, horizon, arena) = plt.subplots(1, 3, figsize=(16, 4.5))
    curve.plot(history, linewidth=0.6)
    curve.set(xlabel="step", ylabel="weighted x-space loss", yscale="log", title="dynamics training")

    for index, (label, error) in enumerate(errors.items()):
        horizon.plot(np.arange(1, HORIZON + 1), error[:, 0], color=f"C{index}", label=f"{label}, ego")
        horizon.plot(np.arange(1, HORIZON + 1), error[:, 1:].mean(axis=1), color=f"C{index}", linestyle="--")
    horizon.set(xlabel="dreamed steps", ylabel="position error", title="held-out error by horizon (dashed: drifters)")
    horizon.legend(fontsize=6)

    for vehicle in range(NUM_VEHICLES):
        arena.plot(path[:end, vehicle, 0], path[:end, vehicle, 1], color=f"C{vehicle}", alpha=0.35, linewidth=3)
        arena.plot(path[:PROMPT_LENGTH, vehicle, 0], path[:PROMPT_LENGTH, vehicle, 1], color=f"C{vehicle}", linewidth=3)
        for sample in dreams[:, :, vehicle]:
            arena.plot(sample[:, 0], sample[:, 1], color=f"C{vehicle}", linestyle="--", linewidth=0.8)
    arena.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal",
              title="truth (faint), prompt (solid), dreams (dashed)")
    figure.tight_layout()
    show_figures("world_model_diffusion", {
        "overview": figure,
        "denoising": plot_denoising(denoiser, lambda latents: decode(tokenizer, latents * scale + center),
                                    held_latents[:1, :PROMPT_LENGTH], actions_before_frames(held_actions)[:1],
                                    vehicle_positions(held_frames[0, PROMPT_LENGTH]), rng),
    })


if __name__ == "__main__":
    main()
