"""World model page: a network that learns an arena from video-like frames, dreams on, and can be steered."""

import time

import dream_model_toy_example as dreaming
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import world_model_toy_example as world
from common import emit_figure, emit_metrics, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_constants import VehicleAction
from polyergalio.generators.toy_world import drive, vehicle_positions
from polyergalio.visuals.figure_utils import shared_legend

MODEL_KEY = "world_model"
NUM_HELD_OUT = 100
DIAGRAM = [
    ("Frames", "Perception: frames to latents"),
    ("Perception: frames to latents", "Memory: Spectre generator"),
    ("Actions", "Memory: Spectre generator"),
    ("Memory: Spectre generator", "Mixture over the next latent"),
    ("Mixture over the next latent", "Draw one, feed it back"),
    ("Draw one, feed it back", "Perception: latents to frames"),
]


def train(vision_steps: int, memory_steps: int, seed: int) -> None:
    """Train perception and memory, then test the model for what a world model needs."""
    world.VISION_TRAIN_STEPS, world.MEMORY_TRAIN_STEPS = vision_steps, memory_steps
    seed_layers(seed)
    data = RandomDatasetGenerator(random_seed=seed)
    frames, actions, _ = data.generate("world", num_samples=world.NUM_TRAIN_EPISODES, verbose=False)
    held_frames, held_actions, _ = data.generate("world", num_samples=NUM_HELD_OUT, verbose=False)
    model = world.train_world_model(frames, actions)
    keep({MODEL_KEY: dict(model=model, frames=held_frames, actions=held_actions)})

    errors = world.forecast_errors(model, held_frames, held_actions, data.rng)
    world.print_errors(errors)
    seen = vehicle_positions(model.picture(model.see(held_frames)))
    model.imagine(held_frames[:1], held_actions[:1], 0.0, data.rng)
    start = time.perf_counter()
    model.imagine(held_frames[:1], held_actions[:1], 0.0, data.rng)
    per_tick = (time.perf_counter() - start) / world.HORIZON
    emit_metrics(
        blur_of_perception=float(np.linalg.norm(seen - vehicle_positions(held_frames), axis=-1).mean()),
        ego_error_10_steps_ahead=float(errors["dream, tau 0"][9, 0]),
        with_the_wrong_actions=float(errors["dream, tau 0, wrong actions"][9, 0]),
        dreamed_ticks_per_second=int(1 / per_tick),
    )
    emit_figure("Three dreams of the future", world.plot_dreams(model, held_frames, held_actions, data.rng),
                "Solid is what the model was shown. Dashed are several ways it imagines things going on, faint is what really "
                "happened. The controlled vehicle (blue) should stay close; the drifters turn at random, so their dreams should fan out.")
    emit_figure("How long do dreams stay true?", world.plot_horizon(errors),
                "Distances are in an arena two units wide. Dreaming with another car's actions is the control: if that were just "
                "as good, the model would be ignoring the wheel.")
    paths = dreaming.what_if(model, held_frames, held_actions, data.rng)
    emit_figure("What if I had steered?", dreaming.plot_what_if(paths, held_frames),
                "One start, three commands. The faint lines follow the arena's own rules. The model never saw these commands on "
                "these episodes.")
    emit_figure("What surprises it", world.plot_surprise(model, held_frames, held_actions),
                "Surprise is how unlikely the next frame was. It should jump exactly when a drifter changes direction, the one "
                "thing nobody could have known.")
    emit_figure("What its latents mean", world.plot_traversal(model, held_frames),
                "Move one latent coordinate, and see which part of the picture moves. Nothing asked them to line up with "
                "vehicles: some rows stay with one, others move several at once.")
    emit_figure("It cannot peek ahead", dreaming.plot_causal(dreaming.tick_influence(model, held_frames[:8], held_actions[:8])),
                "Which inputs reach which prediction. Anything above the diagonal would be a leak from the future.")


def take_the_wheel() -> None:
    """One episode, steered by the sliders."""
    stored = st.session_state[MODEL_KEY]
    model, frames, actions = stored["model"], stored["frames"], stored["actions"]
    st.markdown("##### Take the wheel")
    st.caption("Hold a command from the end of the prompt on. Dashed is the dream, faint is where the arena's rules take the "
               "controlled vehicle. Nothing stops that vehicle at the edge, but in training its driver always turned back, so past "
               "the edge the model is guessing.")
    columns = st.columns(4)
    episode = int(columns[0].number_input("Episode", 0, len(frames) - 1, 2, key="world_episode"))
    turn = columns[1].slider("Steer (left is positive)", -1.0, 1.0, 0.3, 0.1, key="world_turn")
    accelerate = columns[2].slider("Accelerate", -1.0, 1.0, 0.0, 0.1, key="world_accelerate")
    ticks = int(columns[3].slider("Ticks", 3, world.HORIZON, 8, key="world_ticks"))
    prompt = world.PROMPT_LENGTH
    steered = actions[episode:episode + 1, : prompt + world.HORIZON].copy()
    steered[:, prompt - 1:, VehicleAction.TURN] = turn
    steered[:, prompt - 1:, VehicleAction.ACCELERATE] = accelerate
    chosen = frames[episode:episode + 1]
    dreamed = vehicle_positions(model.imagine(chosen, steered, 0.0, np.random.default_rng(0))[0])[0, :ticks]
    truth = drive(chosen[:, prompt - 1], steered[:, prompt - 1:][:, :ticks])[0]
    path = vehicle_positions(chosen[0, :prompt])
    figure, axis = plt.subplots(figsize=(9, 8.6))
    axis.plot(*np.vstack([path[-1:, 0], truth]).T, color="C0", alpha=0.35, linewidth=5, label="where the rules take it")
    for vehicle in range(world.NUM_VEHICLES):
        axis.plot(*path[:, vehicle].T, color=f"C{vehicle}", linewidth=3, label=f"{world.vehicle_name(vehicle)}, prompt")
        axis.plot(*np.vstack([path[-1:, vehicle], dreamed[:, vehicle]]).T, color=f"C{vehicle}", linestyle="--", label=f"{world.vehicle_name(vehicle)}, dream")
    world.draw_arena(axis, f"the dream ends {np.linalg.norm(dreamed[-1, 0] - truth[-1]):.2f} from the truth")
    shared_legend(figure, columns=4)
    show_figure(figure)


def render() -> None:
    intro(
        "Can a network carry a world around in its head?",
        "Three vehicles drive an arena; one is controlled, two wander. Perception learns to squeeze a frame into a few "
        "numbers. Memory learns which numbers come next, given the action, as a mixture, because the wanderers can go "
        "several ways. Fed its own predictions, it dreams on without the arena.",
        ["Does the controlled vehicle in the dream obey the wheel? Steer it yourself at the bottom.",
         "Do dreams agree where the future is settled, and disagree where it is not?",
         "The surprise curve finds the moments nobody could have predicted."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings)
    vision_steps = int(row.number_input("Perception steps", 500, 20000, 6000, step=500, key="world_vision"))
    memory_steps = int(row.number_input("Memory steps", 100, 5000, 800, step=100, key="world_memory"))
    seed = int(row.number_input("Seed", 0, 9999, world.SEED, key="world_seed"))
    settings.caption("The defaults take a few minutes. More steps give steadier dreams.")
    with inside:
        model_sections(
            "world",
            {"The whole loop": ModelView(steps=DIAGRAM), "Perception": ModelView(world.build_perception),
             "Memory": ModelView(lambda: world.build_memory()[0])},
            {"Perception": world.build_perception, "One memory block": world.block_config, "Memory": world.build_memory},
        )
    with results:
        run_panel("world", train, vision_steps, memory_steps, seed, label="Train and dream")
        if MODEL_KEY in st.session_state:
            take_the_wheel()
