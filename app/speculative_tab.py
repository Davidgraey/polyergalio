"""Speculative generation page: drafts that save passes through the main model."""

import NNet_speculative_generation_example as speculative
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.generators import RandomDatasetGenerator


def run(decoder: str, blocks: list, future_steps: int, noise: float, steps: int, seed: int) -> None:
    """Train one generator per depth and time it with and without speculation."""
    speculative.NUM_FUTURE_STEPS, speculative.NOISE, speculative.TRAIN_STEPS = future_steps, noise, steps
    speculative.READOUT_EVERY = max(1, steps // 8)
    results, histories = {}, {}
    for num_blocks in sorted(blocks):
        seed_layers(seed)
        data = RandomDatasetGenerator(random_seed=seed)
        order, prompt = speculative.draw_sequences(data, speculative.GENERATION_BATCH, speculative.PROMPT_LENGTH)
        network, embedding, generator = speculative.build_network(decoder, num_blocks)
        histories[num_blocks] = speculative.train(network, order, data, lambda: speculative.compare(generator, embedding, order, prompt))
        results[num_blocks] = histories[num_blocks][-1]
        speculative.report(f"{num_blocks} blocks", results[num_blocks])
    deepest = results[max(results)]
    emit_metrics(same_tokens="yes" if all(result["same"] for result in results.values()) else "no", drafts_kept=float(deepest["kept"]),
                 main_passes=f"{deepest['passes']} for {speculative.NUM_GENERATED} tokens",
                 speed_up=f"{deepest['plain ms'] / deepest['speculative ms']:.2f}x")
    emit_figure("Time, with and without drafts", speculative.plot_blocks(results),
                "A draft costs about one block, and saves a pass through all of them. So the deeper the main model, the more "
                "there is to win; with one block, drafting costs more than it saves.")
    emit_figure("Drafts are only worth something once they are right", speculative.plot_history(histories[max(histories)]),
                "An untrained model drafts nonsense, every draft is thrown away, and every token still needs its own pass.")
    emit_table("Measurements", pd.DataFrame(results).T.rename_axis("blocks"))


def render() -> None:
    intro(
        "Can guessing ahead make generation faster without changing it?",
        "Small prediction depths draft the next few tokens. The main model then checks all of them in one pass and keeps "
        "those it agrees with. With greedy decoding the result is the same, token for token, as generating one at a time; "
        "only the number of expensive passes changes.",
        ["'Same tokens' must say yes: speculation may never change the answer.",
         "How deep does the main model have to be before drafting pays?",
         "More noise in the data makes the future harder to guess."],
    )
    settings, inside, results = page_sections()
    blocks = settings.multiselect("Main blocks to compare", [1, 2, 3, 4, 6, 8], list(speculative.COMPARED_BLOCKS), key="spec_blocks")
    row = setting_row(settings)
    decoder = row.selectbox("Decoder", list(speculative.DECODERS), key="spec_decoder")
    future_steps = int(row.number_input("Tokens predicted per step", 2, 5, 3, key="spec_future"))
    noise = row.slider("Noise in the sequences", 0.0, 0.5, speculative.NOISE, 0.05, key="spec_noise")
    steps = int(row.number_input("Training steps", 50, 2000, 200, step=50, key="spec_steps"))
    seed = int(row.number_input("Seed", 0, 9999, speculative.SEED, key="spec_seed"))
    with inside:
        model_sections(
            "spec",
            {f"{count} main blocks": ModelView(lambda count=count: speculative.build_network(decoder, count)[0]) for count in blocks or [1]},
            {"The network": speculative.build_network},
        )
    with results:
        if blocks:
            run_panel("spec", run, decoder, blocks, future_steps, noise, steps, seed, label="Train and time")
        else:
            st.warning("Choose at least one depth.")
