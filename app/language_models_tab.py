"""Causal mechanisms page: one small language model per way of looking back, trained on the same stories."""

import NNet_language_models_example as example
import numpy as np
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep, report, page_job
from model_view import ModelView, model_sections
from polyergalio.generators import RandomDatasetGenerator

MODEL_KEY = "lm_models"
DESCRIPTIONS = {
    "multi-head": "compares each token with every earlier one and reads the ones that match.",
    "multi-scale window": "the same, but each group of heads sees only the last few tokens, twice as many as the group before.",
    "latent": "multi-head whose keys and values are rebuilt from one small vector per token, so there is less to remember.",
    "windowed latent": "latent within fixed blocks; nothing crosses from one block to the next.",
    "linear": "keeps running averages and never looks at single tokens again, so its memory never grows.",
    "spectre": "slides one filter over the past. What was read so far decides the filter's shape.",
    "spectre latent": "spectre whose filter and values are both rebuilt from small vectors that all heads share.",
    "fda": "a smoother filter, made of a few frequency bands.",
    "fdma": "fda, with some heads filtering the whole text and others only a half, a quarter or an eighth of it.",
}


def configure(settings: dict) -> None:
    """Point the example module's constants at the chosen settings."""
    for name, value in settings.items():
        setattr(example, name, value)


def train_models(settings: dict, mechanisms: list) -> None:
    """Train one model per mechanism on the same batches and compare what they learned, reach for and cost."""
    configure(settings)
    corpus = example.draw_corpus(RandomDatasetGenerator(random_seed=settings["SEED"]))
    perfect = example.perfect_reader(corpus.held_out)
    models = {}
    for index, name in enumerate(mechanisms):
        def readout(step: int) -> None:
            report((index + step / example.TRAIN_STEPS) / len(mechanisms), text=f"{name}: step {step} of {example.TRAIN_STEPS}")

        report(index / len(mechanisms), text=f"{name}: starting")
        models[name] = example.train(name, corpus, settings["SEED"], readout)
    report(1.0, "Reading and writing")
    keep({MODEL_KEY: dict(models=models, corpus=corpus, settings=settings)})

    emit_metrics(**{name: model.history["accuracy"][-1] for name, model in models.items()}, perfect_reader=perfect["accuracy"])
    emit_figure("Learning", example.plot_learning(models, perfect),
                "Next-token loss and accuracy on held-out stories. Nobody can pass the dotted line: the stories contain real "
                "chance, and it is what someone who knew all their rules would score.")
    emit_figure("Which words can it know?",
                example.plot_roles({name: example.accuracy_by_role(model, corpus.held_out) for name, model in models.items()}, perfect["roles"]),
                "Read a column at a time. The subject's return and the next step are settled a whole sentence earlier, so they test "
                "how far a mechanism can look back. The rest of a step only needs the words beside it.")
    emit_figure("How far back does it look?",
                example.plot_reach({name: example.reach(model, corpus.held_out) for name, model in models.items()}),
                "One earlier token is hidden at a time, and the curve is how much of the prediction moves. Bumps at about one, two "
                "and three sentences back are the subject being looked up. A line at zero cannot see that far.")
    story, scored = corpus.held_out.tokens[0], example.word_mask(corpus.held_out)[0]
    ends = np.flatnonzero(np.array(corpus.pieces(story)) == ".")
    emit_figure("Where does it look, exactly?",
                example.plot_maps({name: example.hidden_token_effect(model, story, scored) for name, model in models.items()}, ends),
                "The same test on one story: a row is a prediction, a column a hidden token, lines mark sentences. Short diagonals "
                "are the subject being copied, word by word. Marks that stay at the left edge read its first mention every time; "
                "marks that run alongside the main diagonal read the sentence just before.")
    emit_figure("Does its writing hold together?",
                example.plot_scores({name: example.writing_scores(model, corpus) for name, model in models.items()}),
                "Each model continues held-out openings. Bars are the share of written words that keep the subject, follow the "
                "routine and stay in the theme's places. Mistakes add up here, because each one becomes something to read.")
    emit_table("What does it cost?", pd.DataFrame({name: example.cost(model, corpus) for name, model in models.items()}).T.round(2),
               "Everything outside the mechanism is the same size in every row. 'Numbers kept' is what the model has to remember to "
               "write the next token at the end of a story, all blocks together; for spectre it includes tables made in advance.")


def inspect_word() -> None:
    """One prediction in one held-out story: what every model gave it, and which words that rests on."""
    stored = st.session_state[MODEL_KEY]
    models, corpus = stored["models"], stored["corpus"]
    st.markdown("##### What was this word read from?")
    st.caption("Pick a word in a story no model has seen. Shading is how much its probability falls when that earlier word is "
               "hidden. A right answer with nothing shaded means no single word was needed: the same fact was read in several places.")
    row = setting_row(st)
    story = int(row.number_input("Held-out story", 0, len(corpus.held_out_texts) - 1, 0, key="lm_story"))
    words = corpus.held_out.words[story]
    places = [index for index, word in enumerate(words) if word.role and index > 0]
    start = next((index for index, place in enumerate(places) if words[place].role == example.NEXT), 0)
    position = row.selectbox("Word", places, index=start, key=f"lm_word_{story}",
                             format_func=lambda index: f"{index + 1}. {words[index].text} ({words[index].role})")
    tokens = corpus.held_out.tokens[story]
    show_figure(example.plot_evidence(models, corpus, tokens, position))
    guesses = {}
    for name, model in models.items():
        probabilities = example.token_evidence(model, tokens, position)[1]
        best = np.argsort(-probabilities)[:3]
        guesses[name] = [f"{piece.strip(chr(0x2581))} {probabilities[token]:.0%}" for piece, token in zip(corpus.pieces(best), best)]
    st.dataframe(pd.DataFrame(guesses, index=["first guess", "second", "third"]).T)


def write_story() -> None:
    """An opening of the user's own, continued by every model."""
    stored = st.session_state[MODEL_KEY]
    models, corpus = stored["models"], stored["corpus"]
    lexicon = corpus.lexicon
    agents = {agent: theme for theme in lexicon.themes.values() for agent in theme.agents}
    st.markdown("##### Write a story")
    st.caption("Choose who and what, and every model carries on. Green words are the ones the opening asks for, red ones break its "
               "rules, and plain ones were free. Raise the temperature to let less likely words through.")
    size = len(agents)
    unseen = corpus.held_out_texts[0]
    determiner, adjective, rest = unseen.split(" ", 2)
    row = setting_row(st)
    subject = " ".join((
        row.selectbox("Which", lexicon.determiners, index=lexicon.determiners.index(determiner), key=f"lm_determiner_{size}"),
        row.selectbox("What kind of", lexicon.adjectives, index=lexicon.adjectives.index(adjective), key=f"lm_adjective_{size}"),
        row.selectbox("Who", list(agents), index=list(agents).index(example.starting(tuple(agents), rest)), key=f"lm_agent_{size}"),
    ))
    theme = next(theme for agent, theme in agents.items() if subject.endswith(f" {agent}"))
    step = row.selectbox("Does what", [routine[0] for routine in theme.routines], key=f"lm_step_{theme.routines[0][0]}")
    place = row.selectbox("Where", theme.places, key=f"lm_place_{theme.places[0]}_{size}")
    row = setting_row(st)
    temperature = row.slider("Temperature", 0.0, 2.0, example.TEMPERATURE, 0.1, key="lm_temperature")
    seed = int(row.number_input("Draw", 0, 999, 0, key="lm_draw"))
    opening = f"{subject} {step} {place} {lexicon.adverbs[0]}."
    seen = any(text.startswith(f"{subject} ") for text in corpus.texts)
    st.caption(f"\"{subject}\" is " + ("in the training stories." if seen else "in none of the training stories, so it can only be copied."))
    prompt = example.tokenize(corpus, opening)[None]
    show_figure(example.plot_writing(
        {name: example.decode(corpus, example.write(model, corpus, prompt, temperature, seed)["tokens"][0]) for name, model in models.items()},
        lexicon,
    ))


def render() -> None:
    intro(
        "Same model, same stories: what changes when only the way of looking back does?",
        "A language model predicts the next word from the words before it, and all that differs here is the layer that reads "
        "those words. Every model has the same width, heads and blocks and sees the same batches. The stories, built from the "
        "lexicon, follow one subject through a routine, so it is known which words can be known, and from where.",
        ["Copying a subject never seen in training takes real looking back. Which mechanisms manage it?",
         "Attention looks things up, filters slide over the past. The maps show the difference.",
         "Shrink the window or the blocks in the settings and watch what is lost first."],
    )
    settings_section, inside, results = page_sections()
    with settings_section:
        mechanisms = st.multiselect("Mechanisms", example.MECHANISMS, list(example.MECHANISMS), key="lm_mechanisms")
        for name in mechanisms:
            st.caption(f"**{name}**: {DESCRIPTIONS[name]}")
        row = setting_row(st, "Stack, the same for all")
        settings = {
            "HIDDEN_DIMENSION": int(row.number_input("Hidden size", 16, 256, 64, step=16, key="lm_hidden")),
            "NUM_HEADS": int(row.number_input("Heads", 1, 16, 4, key="lm_heads")),
            "NUM_BLOCKS": int(row.number_input("Decoder blocks", 1, 8, 2, key="lm_blocks")),
        }
        row = setting_row(st, "Training")
        settings.update({
            "TRAIN_STEPS": int(row.number_input("Training steps", 20, 5000, 500, step=50, key="lm_steps")),
            "BATCH_SIZE": int(row.number_input("Batch size", 4, 256, 32, step=4, key="lm_batch")),
            "LEARNING_RATE": float(row.number_input("Learning rate", 1e-4, 0.05, 3e-3, step=1e-3, format="%.4f", key="lm_rate")),
            "SEED": int(row.number_input("Seed", 0, 9999, 0, key="lm_seed")),
        })
        st.caption("Expect up to a minute or so per mechanism with these defaults. Remove some above for a quicker look.")
        with setting_row(st.expander("What each mechanism is given")):
            settings.update({
                "WINDOW": int(st.number_input("Window (windowed, multi-scale)", 4, 128, 16, step=4, key="lm_window")),
                "KV_RANK": int(st.number_input("Latent width (the latent ones)", 4, 256, 32, step=4, key="lm_rank")),
                "CHUNK_SIZE": int(st.number_input("Tokens per filter (spectre, fda, fdma)", 1, 64, 8, key="lm_chunk")),
                "NUM_BANDS": int(st.number_input("Frequency bands (fda, fdma)", 2, 64, 16, key="lm_bands")),
            })
        with setting_row(st.expander("Stories")):
            settings.update({
                "NUM_THEMES": int(st.number_input("Themes of the lexicon", 1, 14, 4, key="lm_themes")),
                "WORDS_PER_CLASS": int(st.number_input("Words of each kind", 2, 16, 8, key="lm_words")),
                "NUM_STORIES": int(st.number_input("Training stories", 200, 20000, 4000, step=200, key="lm_stories")),
                "SEQUENCE_LENGTH": int(st.selectbox("Tokens per story", [32, 64, 128], index=1, key="lm_length")),
                "VOCABULARY": int(st.number_input("Vocabulary, at most", 400, 2000, 1000, step=100, key="lm_vocabulary")),
            })
    if not mechanisms:
        results.warning("Choose at least one mechanism.")
        return
    if settings["HIDDEN_DIMENSION"] % settings["NUM_HEADS"]:
        results.warning("The hidden size must be divisible by the number of heads.")
        return
    if page_job() is None:
        configure(settings)
    with inside:
        model_sections(
            "lm",
            {name: ModelView(lambda name=name: example.build_network(name, example.VOCABULARY)) for name in mechanisms},
            {"The causal layer": example.attention_config, "The network around it": example.build_network},
        )
    with results:
        run_panel("lm", train_models, settings, mechanisms, label=f"Train {len(mechanisms)} model" + "s" * (len(mechanisms) > 1))
        if MODEL_KEY in st.session_state:
            configure(st.session_state[MODEL_KEY]["settings"])
            inspect_word()
            write_story()
