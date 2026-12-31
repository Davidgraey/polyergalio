"""
Does the world model of world_model_toy_example.py have what a world model needs?

    causal : time flows forward only. Changing a later frame or action must not move an earlier prediction
    interactive : it answers to actions. From one start, steering left, straight and right must give three dreams that
        match where the arena's own rules take the vehicle
    persistent : it stays coherent over long dreams. Position error grows, but vehicles must remain vehicles: the
        heading's cosine and sine keep describing an angle
    real-time : a dreamed tick must take less time than the tick it stands for
    physically accurate : a vehicle moves along its heading, by its speed

Each is measured on held-out episodes, and next to the same measure on real frames where there is one.

Figures
    causal : which input ticks reach which predictions
    what_if : dreamed paths of the controlled vehicle under each steering command, over the true ones
    persistent, physical : the two measures by dreamed step, against real frames

Run: python dream_model_toy_example.py
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_configs import WorldConfig
from polyergalio.generators.generator_constants import VehicleAction, VehicleFeature
from polyergalio.generators.toy_world import drive, vehicle_positions
from world_model_toy_example import (
    DATA_DIMENSION,
    HORIZON,
    NUM_HELD_OUT_EPISODES,
    NUM_TRAIN_EPISODES,
    NUM_VEHICLES,
    PROMPT_LENGTH,
    SEED,
    SEQUENCE_LENGTH,
    WorldModel,
    draw_arena,
    train_world_model,
)
from polyergalio.visuals.figure_utils import shared_legend

COMMANDS = {"left": 0.3, "straight": 0.0, "right": -0.3}
COMMAND_COLORS = {"left": "#118ab2", "straight": "#f4a261", "right": "#8338ec"}
COMMAND_STEPS = 10
NUM_EVALUATED = 100


# -------------    causal    --------------------------------------------------
def tick_influence(model: WorldModel, frames: NDArray, actions: NDArray, step: float = 0.1) -> NDArray:
    """
    (SEQUENCE_LENGTH, SEQUENCE_LENGTH) mean movement of the next-frame prediction made at each tick when an input tick
    is nudged. Later steps' heads are left out: a depth reads the frames between by design.
    """
    inputs = np.concatenate([model.see(frames[:, :SEQUENCE_LENGTH]), actions[:, :SEQUENCE_LENGTH]], axis=-1)
    model.network.eval()
    predict = lambda values: model.network.forward(values)[:, :, 0]
    before = predict(inputs)
    influence = np.empty((SEQUENCE_LENGTH, SEQUENCE_LENGTH))
    for tick in range(SEQUENCE_LENGTH):
        nudged = inputs.copy()
        nudged[:, tick] += step
        change = np.abs(predict(nudged) - before)
        influence[:, tick] = change.reshape(len(inputs), SEQUENCE_LENGTH, -1).mean(axis=(0, 2))
    return influence


def plot_causal(influence: NDArray) -> Figure:
    figure, axis = plt.subplots(figsize=(8, 6.6))
    image = axis.imshow(np.log10(np.maximum(influence, 1e-8)), cmap="Greens")
    axis.set(xlabel="input tick that changed", ylabel="prediction made at tick", title="Nothing above the diagonal: no peeking ahead")
    figure.colorbar(image, ax=axis, label="log10 of the movement")
    figure.tight_layout()
    return figure


# -------------    interactive    ---------------------------------------------
def what_if(model: WorldModel, frames: NDArray, actions: NDArray, rng: np.random.Generator) -> dict[str, tuple[NDArray, NDArray]]:
    """
    The controlled vehicle's path under each constant command, given from the last prompt frame on.

    Returns
    -------
    command -> dreamed and true (episodes, COMMAND_STEPS, 2) paths
    """
    paths = {}
    for command, turn in COMMANDS.items():
        steered = actions[:, :PROMPT_LENGTH + HORIZON].copy()
        steered[:, PROMPT_LENGTH - 1:] = 0.0
        steered[:, PROMPT_LENGTH - 1:, VehicleAction.TURN] = turn
        dreamed = vehicle_positions(model.imagine(frames, steered, 0.0, rng)[0])[:, :COMMAND_STEPS, 0]
        paths[command] = dreamed, drive(frames[:, PROMPT_LENGTH - 1], steered[:, PROMPT_LENGTH - 1:][:, :COMMAND_STEPS])
    return paths


def command_errors(paths: dict) -> dict[str, dict[str, float]]:
    """How far each dream ends from the true end of every command; the diagonal should be the smallest."""
    return {
        command: {other: float(np.linalg.norm(dreamed[:, -1] - truth[:, -1], axis=-1).mean()) for other, (_, truth) in paths.items()}
        for command, (dreamed, _) in paths.items()
    }


def plot_what_if(paths: dict, frames: NDArray, episodes: tuple = (0, 1, 2)) -> Figure:
    figure, axes = plt.subplots(1, len(episodes), figsize=(12, 5), squeeze=False)
    for axis, episode in zip(axes[0], episodes):
        prompt = vehicle_positions(frames[episode, :PROMPT_LENGTH])[:, 0]
        axis.plot(*prompt.T, color="black", linewidth=3, label="same start")
        for command, (dreamed, truth) in paths.items():
            for path, style in ((truth[episode], dict(alpha=0.35, linewidth=4, label=f"{command}: truth")), (dreamed[episode], dict(linestyle="--", label=f"{command}: dream"))):
                axis.plot(*np.vstack([prompt[-1:], path]).T, color=COMMAND_COLORS[command], **style)
        draw_arena(axis, f"episode {episode}")
    figure.suptitle("Same start, three commands")
    shared_legend(figure, columns=4)
    return figure


# -------------    persistent and physical    ---------------------------------
def heading_error(frames: NDArray) -> NDArray:
    """(episodes, length, vehicles) how far each heading's cosine and sine are from describing an angle."""
    vehicles = 2 * frames.reshape(*frames.shape[:2], NUM_VEHICLES, DATA_DIMENSION) - 1
    return np.abs(np.hypot(vehicles[..., VehicleFeature.COS], vehicles[..., VehicleFeature.SIN]) - 1)


def motion_error(frames: NDArray) -> NDArray:
    """(episodes, length - 1, vehicles) gap between where a vehicle went and where its own heading and speed put it."""
    vehicles = frames.reshape(*frames.shape[:2], NUM_VEHICLES, DATA_DIMENSION)
    direction = 2 * vehicles[..., [VehicleFeature.COS, VehicleFeature.SIN]] - 1
    expected = WorldConfig.time_step * vehicles[..., VehicleFeature.SPEED, None] * direction
    return np.linalg.norm(np.diff(vehicle_positions(frames), axis=1) - expected[:, 1:], axis=-1)


def plot_by_step(measures: dict[str, NDArray], title: str, ylabel: str, reference: tuple[str, float] = None) -> Figure:
    figure, axis = plt.subplots(figsize=(10, 5))
    for label, values in measures.items():
        axis.plot(np.arange(1, len(values) + 1), values, label=label)
    if reference is not None:
        axis.axhline(reference[1], color="gray", linestyle=":", label=reference[0])
    axis.set(title=title, xlabel="dreamed steps", ylabel=ylabel, ylim=(0, None))
    axis.legend()
    figure.tight_layout()
    return figure


def main():
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    train_frames, train_actions, _ = data.generate("world", num_samples=NUM_TRAIN_EPISODES)
    held_frames, held_actions, _ = data.generate("world", num_samples=NUM_HELD_OUT_EPISODES)
    model = train_world_model(train_frames, train_actions)
    frames, actions = held_frames[:NUM_EVALUATED], held_actions[:NUM_EVALUATED]
    print(f"\nmeasured on {NUM_EVALUATED} held-out episodes")

    influence = tick_influence(model, frames[:8], actions[:8])
    ahead = influence[np.triu_indices(SEQUENCE_LENGTH, k=1)].max()
    print(f"causal       largest movement of a prediction by a later input {ahead:.1e}, by its own input {np.diag(influence).mean():.1e}")

    paths = what_if(model, frames, actions, data.rng)
    print(f"interactive  distance between the dream's end after {COMMAND_STEPS} steps and each command's true end")
    for command, errors in command_errors(paths).items():
        print(f"             told {command:9s}" + "  ".join(f"{other} {error:.3f}" for other, error in errors.items()))

    dreamed, _ = model.imagine(frames, actions, 0.0, data.rng)
    real = frames[:, PROMPT_LENGTH:PROMPT_LENGTH + HORIZON]
    seen = model.picture(model.see(real))
    bent, bent_seen = heading_error(dreamed).mean(axis=(0, 2)), heading_error(seen).mean(axis=(0, 2))
    print(f"persistent   heading error {bent[:5].mean():.3f} in the first 5 steps, {bent[-5:].mean():.3f} in the last 5; "
          f"{bent_seen.mean():.3f} for real frames through perception")

    model.imagine(frames[:1], actions[:1], 0.0, data.rng)
    start = time.perf_counter()
    model.imagine(frames[:1], actions[:1], 0.0, data.rng)
    per_tick = (time.perf_counter() - start) / HORIZON
    print(f"real-time    {1e3 * per_tick:.2f} ms per dreamed tick, {1 / per_tick:.0f} ticks per second")

    slip, slip_seen = motion_error(dreamed).mean(axis=(0, 2)), motion_error(seen).mean(axis=(0, 2))
    step_length = np.linalg.norm(np.diff(vehicle_positions(real), axis=1), axis=-1).mean()
    print(f"physical     motion off its own heading and speed by {slip.mean():.4f} per step, {slip_seen.mean():.4f} for real frames "
          f"through perception, {motion_error(real).mean():.1e} for real frames; a step is {step_length:.4f} long")

    show_figures("dream_model", {
        "causal": plot_causal(influence),
        "what_if": plot_what_if(paths, frames),
        "persistent": plot_by_step({"dream": bent, "real frames through perception": bent_seen},
                                   "Do headings stay headings?", "|(cos, sin)| off 1"),
        "physical": plot_by_step({"dream": slip, "real frames through perception": slip_seen},
                                 "Do vehicles go where they point?", "distance off per step", ("length of a step", step_length)),
    })


if __name__ == "__main__":
    main()
