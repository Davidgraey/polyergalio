"""
Vision + Memory + Controller (VMC)
Toy world model: Perception (NVPVAE) -> Memory (multi-step Spectre generator, mixture density head) -> dreaming.

Three vehicles drive a square arena. Vehicle 0 is controlled by an action (turn, accelerate). The others drift between
turning left, going straight and turning right at random, so the next frame is a mixture and not a point.

Perception trains first and is then frozen. Memory trains on Perception's latents and the ego action. Dreaming primes
Memory with real frames, then feeds its own sampled latents back with the ego actions replayed, with no World involved.

Figures
    training : Memory's loss
    horizon : position error by dreamed step, against simple forecasts and against dreaming with another car's actions
    dreams : one episode, its prompt, and several dreams of how it goes on
    latent : Perception's learned prior, with encoded frames
    traversal : what each latent coordinate means, as the change in every frame feature when it moves
    surprise : how unsure Memory is at each tick, which rises when a drifter switches direction

dream_model_toy_example.py asks of the same model whether it has the properties a world model should.
"""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from example_utilities import seed_layers, show_figures, smooth
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_configs import WorldConfig
from polyergalio.generators.generator_constants import VehicleAction, VehicleFeature
from polyergalio.generators.toy_world import vehicle_positions, wrap_angle
from polyergalio.models.configs import (
    CausalBlockConfig,
    MixtureDensityHeadConfig,
    MultiTokenPredictionConfig,
    SpectreDecoderAttentionConfig,
)
from polyergalio.models.layers import NVPVAEBlock
from polyergalio.models.layers.basic_layers import FullyConnectedLayer
from polyergalio.models.layers.model_heads.prediction_heads import MixtureDensityHead
from polyergalio.models.layers.model_heads.causal_generator import CausalGeneratorBlock
from polyergalio.models.model_loss import MixtureNLLLoss, MultiStepLossWrapper
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.figure_utils import shared_legend

SEED = 0

# ------------- run
READOUT_EVERY = 500

# ------------- simulation: the "world" task, at the generator's own settings
NUM_VEHICLES = WorldConfig.num_vehicles
EPISODE_LENGTH = WorldConfig.episode_length
DATA_DIMENSION = len(VehicleFeature)
ACTION_DIMENSION = len(VehicleAction)
NUM_TRAIN_EPISODES = 1000
NUM_HELD_OUT_EPISODES = 500

# ------------- vision: NVPVAEBlock and its training
INPUT_DIMENSION = NUM_VEHICLES * DATA_DIMENSION
LATENT_DIMENSION = 16
VISION_HIDDEN_DIMENSION = 128
FLOW_HIDDEN_DIMENSION = 128
NUM_COUPLINGS = 3
ACTIVATION_TYPE = "swish"
FLOW_ACTIVATION_TYPE = "tanh"
VISION_TRAIN_STEPS = 12000
VISION_LEARNING_RATE = 2e-3
VISION_BATCH_SIZE = 100

# ------------- memory: CausalGeneratorBlock, MixtureDensityHead, MultiStepLossWrapper and their training
SEQUENCE_LENGTH = 50
HIDDEN_DIMENSION = 128
NUM_HEADS = 8
MEMORY_TOKENS = 5
NUM_FUTURE_STEPS = 2
MIXTURE_COMPONENTS = 3
LOSS_DECAY = 0.66
MEMORY_TRAIN_STEPS = 2000
MEMORY_LEARNING_RATE = 1e-3
MEMORY_BATCH_SIZE = 10

# ------------- memory: dreaming through generate
PROMPT_LENGTH = 12
HORIZON = 50
TEMPERATURE = 0.2
NUM_DREAMS = 5


def build_perception() -> NVPVAEBlock:
    return NVPVAEBlock(INPUT_DIMENSION, LATENT_DIMENSION, hidden_dimension=VISION_HIDDEN_DIMENSION,
                       flow_hidden_dimension=FLOW_HIDDEN_DIMENSION, num_couplings=NUM_COUPLINGS,
                       activation_type=ACTIVATION_TYPE, flow_activation_type=FLOW_ACTIVATION_TYPE)


def train_perception(perception: NVPVAEBlock, frames: NDArray) -> None:
    """Fit the NVPVAE on single frames with its optimal-variance reconstruction loss plus the flow prior's KL."""
    optimizer = Adam(VISION_LEARNING_RATE)
    order = np.random.default_rng(SEED)
    flat = frames.reshape(-1, frames.shape[-1])
    perception.train()

    for step in range(VISION_TRAIN_STEPS):
        batch = flat[order.integers(0, len(flat), VISION_BATCH_SIZE)]
        perception.zero_gradients()
        reconstruction, gradient = perception.reconstruction_loss(perception(batch), batch)
        perception.backward(gradient)
        optimizer.step(perception)

        if step % READOUT_EVERY == 0 or step == VISION_TRAIN_STEPS - 1:
            print(f"perception step {step:5d}  reconstruction {reconstruction:7.2f}  kl {perception.kl_divergence:6.2f}  "
                  f"variance {perception.observation_variance:.5f}")


def encode(perception: NVPVAEBlock, frames: NDArray) -> NDArray:
    """(episodes, length, LATENT_DIMENSION) deterministic latents of every frame."""
    perception.eval()
    flat = frames.reshape(-1, frames.shape[-1])
    latents, _ = perception.encode(flat, perception.read_labels(None, len(flat), flat.dtype))
    return latents.reshape(*frames.shape[:2], -1)


def decode(perception: NVPVAEBlock, latents: NDArray) -> NDArray:
    """Frames from latents of any leading shape."""
    flat = latents.reshape(-1, latents.shape[-1])
    frames = perception.decode(flat, perception.read_labels(None, len(flat), flat.dtype))
    return frames.reshape(*latents.shape[:-1], -1)


class PackedMixtureNLL(MixtureNLLLoss):
    """MixtureNLLLoss that reads the head's packed output, so MultiStepLossWrapper can call it like any other loss."""
    def __init__(self, head: MixtureDensityHead):
        super().__init__(head.components, head.latent_dim)
        self.head = head

    def forward(self, prediction: NDArray, targets: NDArray, mask: NDArray | None = None) -> float:
        return super().forward(*self.head.unpack(prediction), targets, mask)


def block_config() -> CausalBlockConfig:
    """Settings of one Spectre decoder block, for the generator and for each of its prediction depths."""
    attention = SpectreDecoderAttentionConfig(
        sequence_length=SEQUENCE_LENGTH,
        hidden_dimension=HIDDEN_DIMENSION,
        num_heads=NUM_HEADS,
        memory_tokens=MEMORY_TOKENS,
    )
    return CausalBlockConfig(attention_config=attention)


def build_memory() -> tuple[Network, CausalGeneratorBlock]:
    """Embedding of [z_t, a_t] into a multi-step causal generator over Spectre decoders, read by a mixture density head."""
    generator = CausalGeneratorBlock(
        block_configs=[block_config()],
        head_config=MixtureDensityHeadConfig(
            input_dim=HIDDEN_DIMENSION, latent_dim=LATENT_DIMENSION, components=MIXTURE_COMPONENTS
        ),
        depth_configs=[MultiTokenPredictionConfig(block_config=block_config())] * (NUM_FUTURE_STEPS - 1),
    )
    embed = FullyConnectedLayer(LATENT_DIMENSION + ACTION_DIMENSION, HIDDEN_DIMENSION, "linear")
    net = Network([embed, generator], name="memory")
    print("constructed memory network: ", net)
    return net, generator


def train_memory(network: Network, generator: CausalGeneratorBlock, latents: NDArray, actions: NDArray) -> list[float]:
    """Fit the multi-step mixture density loss on random windows of the stored latents; returns the loss history."""
    loss = MultiStepLossWrapper(PackedMixtureNLL, NUM_FUTURE_STEPS, decay=LOSS_DECAY, loss_kwargs={"head": generator.head})
    optimizer = Adam(MEMORY_LEARNING_RATE)
    order = np.random.default_rng(SEED + 1)
    inputs = np.concatenate([latents, actions], axis=-1)
    window = np.arange(SEQUENCE_LENGTH)
    history = []

    network.train()
    for step in range(1, MEMORY_TRAIN_STEPS + 1):
        episode = order.integers(0, len(latents), MEMORY_BATCH_SIZE)[:, None]
        start = order.integers(0, EPISODE_LENGTH - SEQUENCE_LENGTH + 1, MEMORY_BATCH_SIZE)[:, None]
        network.zero_gradients()
        prediction = network.forward(inputs[episode, start + window])
        history.append(loss.forward(prediction, latents[episode, start + window]))
        network.backward(loss.backward())
        optimizer.step(network)
        if step % READOUT_EVERY == 0:
            steps = " ".join(f"{value:7.2f}" for value in loss.step_losses)
            print(f"memory step {step:5d}  weighted nll {np.mean(history[-READOUT_EVERY:]):7.2f}  per step {steps}")
    return history


def dream(network: Network, generator: CausalGeneratorBlock,
          prompt: NDArray, future_actions: NDArray, temperature: float, rng: np.random.Generator) -> dict:
    """
    Parameters
    ----------
    prompt : (batch, PROMPT_LENGTH, LATENT_DIMENSION + ACTION_DIMENSION) real [z_t, a_t]
    future_actions : (batch, HORIZON - 1, ACTION_DIMENSION) ego actions replayed during the dream
    temperature : tau of the mixture head's sampler

    Returns
    -------
    the generator's result dict; samples is (batch, HORIZON, LATENT_DIMENSION)
    """
    embed = network.layers[0]

    return generator.generate(
        embed.forward(prompt),
        num_future_steps=HORIZON,
        sample=lambda output, tau, draw_rng: generator.head.sample(output, tau, draw_rng),
        feedback=lambda draw, step: embed.forward(np.concatenate([draw, future_actions[:, step]], axis=-1)[:, None])[:, 0],
        temperature=temperature,
        rng=rng,
    )


# -------------    the trained world model    ---------------------------------
@dataclass
class WorldModel:
    """
    perception, network, generator : the trained parts; network is the action embedding into the generator
    center, scale : standardization of the latents Memory works on
    history : Memory's loss per step
    """
    perception: NVPVAEBlock
    network: Network
    generator: CausalGeneratorBlock
    center: NDArray
    scale: NDArray
    history: list

    def see(self, frames: NDArray) -> NDArray:
        """(episodes, length, LATENT_DIMENSION) standardized latents of real frames."""
        return (encode(self.perception, frames) - self.center) / self.scale

    def picture(self, latents: NDArray) -> NDArray:
        """Frames from standardized latents."""
        return decode(self.perception, latents * self.scale + self.center)

    def imagine(self, frames: NDArray, actions: NDArray, temperature: float, rng: np.random.Generator) -> tuple[NDArray, float]:
        """
        Parameters
        ----------
        frames : (episodes, at least PROMPT_LENGTH, ...) real frames that start the dream
        actions : (episodes, at least PROMPT_LENGTH + HORIZON - 1, ACTION_DIMENSION) ego actions, the prompt's included

        Returns
        -------
        (episodes, HORIZON, ...) dreamed frames, and the largest gap between cached and training-time decoding
        """
        self.network.eval()
        prompt = np.concatenate([self.see(frames[:, :PROMPT_LENGTH]), actions[:, :PROMPT_LENGTH]], axis=-1)
        result = dream(self.network, self.generator, prompt, actions[:, PROMPT_LENGTH:PROMPT_LENGTH + HORIZON - 1], temperature, rng)
        return self.picture(result["samples"]), result["cache_difference"]


def train_world_model(frames: NDArray, actions: NDArray) -> WorldModel:
    """Perception on single frames, then Memory on its latents."""
    perception = build_perception()
    print("built perception: ", perception)
    train_perception(perception, frames)
    latents = encode(perception, frames)
    center, scale = latents.mean(axis=(0, 1)), latents.std(axis=(0, 1)) + 1e-6

    network, generator = build_memory()
    print(generator, f"\n{network.num_parameters} memory parameters\n")
    history = train_memory(network, generator, (latents - center) / scale, actions)
    network.eval()
    return WorldModel(perception, network, generator, center, scale, history)


# -------------    explanation    ---------------------------------------------
def forecast_errors(model: WorldModel, frames: NDArray, actions: NDArray, rng: np.random.Generator) -> dict[str, NDArray]:
    """(HORIZON, vehicles) mean position error of simple forecasts, of dreams, and of dreams driven by another car's actions."""
    end = PROMPT_LENGTH + HORIZON
    truth = vehicle_positions(frames[:, PROMPT_LENGTH:end])
    last = vehicle_positions(frames[:, PROMPT_LENGTH - 2:PROMPT_LENGTH])
    ticks = np.arange(1, HORIZON + 1)[None, :, None, None]
    forecasts = {
        "hold last frame": np.repeat(last[:, 1:], HORIZON, axis=1),
        "constant velocity": last[:, 1:] + (last[:, 1] - last[:, 0])[:, None] * ticks,
        "dream, tau 0": vehicle_positions(model.imagine(frames, actions, 0.0, rng)[0]),
        f"dream, tau {TEMPERATURE:g}": vehicle_positions(model.imagine(frames, actions, TEMPERATURE, rng)[0]),
        "dream, tau 0, wrong actions": vehicle_positions(model.imagine(frames, np.roll(actions, 1, axis=0), 0.0, rng)[0]),
    }
    return {label: np.linalg.norm(forecast - truth, axis=-1).mean(axis=0) for label, forecast in forecasts.items()}


def print_errors(errors: dict[str, NDArray]) -> None:
    reported = (1, 5, 10, HORIZON)
    print("\nmean position error over the first n dreamed steps")
    print(f"  {'':40s}" + "".join(f"{f'n={upto}':>8s}" for upto in reported))
    for label, error in errors.items():
        for name, part in (("ego", error[:, 0]), ("drifters", error[:, 1:].mean(axis=1))):
            print(f"  {label + ', ' + name:40s}" + "".join(f"{part[:upto].mean():8.3f}" for upto in reported))


def plot_horizon(errors: dict[str, NDArray]) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for index, (label, error) in enumerate(errors.items()):
        for axis, part in zip(axes, (error[:, 0], error[:, 1:].mean(axis=1))):
            axis.plot(np.arange(1, len(error) + 1), part, color=f"C{index}", label=label)
    axes[0].set(title="controlled vehicle", xlabel="dreamed steps", ylabel="mean position error")
    axes[1].set(title="drifters, whose turns are random", xlabel="dreamed steps")
    shared_legend(figure)
    return figure


def vehicle_name(vehicle: int) -> str:
    return "controlled vehicle" if vehicle == 0 else f"drifter {vehicle}"


def draw_arena(axis, title: str) -> None:
    axis.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", title=title)


def plot_dreams(model: WorldModel, frames: NDArray, actions: NDArray, rng: np.random.Generator, episodes: tuple = (0, 1, 2)) -> Figure:
    """Real paths of a few episodes, with NUM_DREAMS dreams that start from the same prompt."""
    figure, axes = plt.subplots(1, len(episodes), figsize=(12, 5.2), squeeze=False)
    for axis, episode in zip(axes[0], episodes):
        repeated = lambda values: np.repeat(values[episode:episode + 1], NUM_DREAMS, axis=0)
        dreams = vehicle_positions(model.imagine(repeated(frames), repeated(actions), TEMPERATURE, rng)[0])
        path = vehicle_positions(frames[episode, :PROMPT_LENGTH + HORIZON])
        for vehicle in range(NUM_VEHICLES):
            axis.plot(*path[:, vehicle].T, color=f"C{vehicle}", alpha=0.35, linewidth=3, label=f"{vehicle_name(vehicle)}: truth")
            axis.plot(*path[:PROMPT_LENGTH, vehicle].T, color=f"C{vehicle}", linewidth=3, label=f"{vehicle_name(vehicle)}: prompt")
            for sample in dreams[:, :, vehicle]:
                axis.plot(*sample.T, color=f"C{vehicle}", linestyle="--", linewidth=1, label=f"{vehicle_name(vehicle)}: dreams")
        draw_arena(axis, f"episode {episode}")
    shared_legend(figure, columns=NUM_VEHICLES)
    return figure


def feature_names() -> list[str]:
    vehicles = ["ego"] + [f"drifter {n}" for n in range(1, NUM_VEHICLES)]
    return [f"{vehicle} {feature.name.lower()}" for vehicle in vehicles for feature in VehicleFeature]


def plot_traversal(model: WorldModel, frames: NDArray, step: float = 1.0) -> Figure:
    """Mean change of every frame feature as each latent coordinate moves up by `step` of its own standard deviations."""
    latents = model.see(frames[:, ::10]).reshape(-1, LATENT_DIMENSION)[:500]
    changes = np.stack([
        (model.picture(latents + step / 2 * direction) - model.picture(latents - step / 2 * direction)).mean(axis=0)
        for direction in np.eye(LATENT_DIMENSION)
    ])
    limit = np.abs(changes).max()
    figure, axis = plt.subplots(figsize=(12, 7))
    image = axis.imshow(changes, cmap="PRGn", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(INPUT_DIMENSION), feature_names(), rotation=60, ha="right")
    axis.set_yticks(range(LATENT_DIMENSION), [f"z{n}" for n in range(LATENT_DIMENSION)])
    axis.set_title("What each latent coordinate moves")
    figure.colorbar(image, ax=axis, label="change per standard deviation")
    figure.tight_layout()
    return figure


def surprise(model: WorldModel, frames: NDArray, actions: NDArray) -> NDArray:
    """(episodes, SEQUENCE_LENGTH - 1) negative log likelihood of each next latent under Memory's mixture."""
    latents = model.see(frames[:, :SEQUENCE_LENGTH])
    model.network.eval()
    output = model.network.forward(np.concatenate([latents, actions[:, :SEQUENCE_LENGTH]], axis=-1))
    next_step = output[:, :-1, 0] if output.ndim == 4 else output[:, :-1]
    loss, values = PackedMixtureNLL(model.generator.head), np.empty(next_step.shape[:2])
    for episode, tick in np.ndindex(values.shape):
        values[episode, tick] = loss.forward(next_step[episode:episode + 1, tick:tick + 1], latents[episode:episode + 1, tick + 1:tick + 2])
    return values


def turn_changes(frames: NDArray) -> NDArray:
    """(episodes, length - 2) largest change of turning rate over the drifters, which marks a switch of direction."""
    vehicles = frames.reshape(*frames.shape[:2], NUM_VEHICLES, DATA_DIMENSION)[:, :, 1:]
    heading = np.arctan2(2 * vehicles[..., VehicleFeature.SIN] - 1, 2 * vehicles[..., VehicleFeature.COS] - 1)
    turn = wrap_angle(np.diff(heading, axis=1))
    return np.abs(np.diff(turn, axis=1)).max(axis=-1)


def plot_surprise(model: WorldModel, frames: NDArray, actions: NDArray, episode: int = 0, count: int = 100) -> Figure:
    """One episode tick by tick, and over many episodes, the surprise on ticks with and without a switch."""
    values = surprise(model, frames[:count], actions[:count])[:, 1:]
    changes = turn_changes(frames[:count, :SEQUENCE_LENGTH])
    switched = changes > 0.02
    ticks = np.arange(2, SEQUENCE_LENGTH)
    figure, (line, spread) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [2, 1]})
    line.plot(ticks, values[episode], marker=".", color="#118ab2", label="surprise")
    line.vlines(ticks[switched[episode]], 0, 1, transform=line.get_xaxis_transform(), color="#ef476f", alpha=0.5, label="a drifter changes its turn")
    line.legend()
    line.set(title="one episode", xlabel="tick", ylabel="surprise (nll of what came next)")
    bins = np.linspace(*np.percentile(values, [0.5, 99.5]), 40)
    spread.hist(values[~switched], bins=bins, density=True, alpha=0.6, color="#118ab2", label=f"no change, mean {values[~switched].mean():.1f}")
    spread.hist(values[switched], bins=bins, density=True, alpha=0.6, color="#ef476f", label=f"change, mean {values[switched].mean():.1f}")
    spread.set(title=f"{count} episodes", xlabel="surprise")
    spread.legend()
    figure.tight_layout()
    return figure


def plot_history(history: list) -> Figure:
    figure, axis = plt.subplots(figsize=(10, 4.8))
    axis.plot(smooth(history), color="black", label="20-step average")
    axis.legend()
    axis.set(xlabel="step", ylabel="weighted mixture nll", title="Memory training")
    figure.tight_layout()
    return figure


def main():
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    train_frames, train_actions, _ = data.generate("world", num_samples=NUM_TRAIN_EPISODES)
    held_frames, held_actions, _ = data.generate("world", num_samples=NUM_HELD_OUT_EPISODES)

    model = train_world_model(train_frames, train_actions)
    seen = vehicle_positions(model.picture(model.see(held_frames)))
    print(f"held-out position error through perception alone: {np.abs(seen - vehicle_positions(held_frames)).mean():.4f}")
    errors = forecast_errors(model, held_frames, held_actions, data.rng)
    print_errors(errors)

    show_figures("world_model", {
        "training": plot_history(model.history),
        "horizon": plot_horizon(errors),
        "dreams": plot_dreams(model, held_frames, held_actions, data.rng),
        "latent": model.perception.plot_latent(x=train_frames.reshape(-1, INPUT_DIMENSION)[:2000]),
        "traversal": plot_traversal(model, held_frames),
        "surprise": plot_surprise(model, held_frames, held_actions),
    })


if __name__ == "__main__":
    main()
