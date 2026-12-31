"""Sentence vectors page: a Spectre encoder squeezes a sentence into one vector and a decoder unpacks it."""

from dataclasses import replace

import NNet_spectre_example as spectre
import numpy as np
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import hold, keep, page_job
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.lexicon import LEXICON, Lexicon
from polyergalio.generators.text_tasks import build_text_processor

MODEL_KEY = "spectre_models"
WALK_KEY = "spectre_walk"
SHARED = "all themes"
SHARED_CLASSES = ("determiners", "adjectives", "adverbs", "conjunctions")
THEME_CLASSES = ("agents", "verbs", "objects", "places")


def configure(hidden: int, heads: int, mlm_steps: int, decoder_steps: int) -> None:
    """Point the example module's constants at the chosen settings."""
    spectre.HIDDEN_DIM = hidden
    spectre.NUM_HEADS = heads
    spectre.MLM_STEPS = mlm_steps
    spectre.DECODER_STEPS = decoder_steps


def parse_words(text: str) -> tuple:
    """Comma separated words as a tuple."""
    return tuple(word.strip() for word in text.split(",") if word.strip())


def lexicon_table() -> pd.DataFrame:
    """The example's part of the lexicon as one row of comma separated words per theme and word class."""
    lexicon = LEXICON.limit(words_per_class=spectre.CORPUS_SETTINGS["words_per_class"])
    rows = [(SHARED, name, getattr(lexicon, name)) for name in SHARED_CLASSES]
    rows += [(label, name, getattr(theme, name)) for label, theme in lexicon.themes.items() for name in THEME_CLASSES]
    return pd.DataFrame([(theme, name, ", ".join(words)) for theme, name, words in rows], columns=["theme", "class", "words"])


def read_lexicon(table: pd.DataFrame) -> Lexicon:
    """The edited table as a Lexicon."""
    words = {(row["theme"], row["class"]): parse_words(row["words"] or "") for _, row in table.iterrows()}
    themes = {
        label: replace(theme, **{name: words[label, name] for name in THEME_CLASSES})
        for label, theme in LEXICON.themes.items()
    }
    return Lexicon(**{name: words[SHARED, name] for name in SHARED_CLASSES}, themes=themes)


def train(lexicon: Lexicon, num_sentences: int, extra: list, seed: int) -> None:
    """Run the example's three stages, keep the trained networks, and show what the vectors hold."""
    seed_layers(seed)
    data = RandomDatasetGenerator(random_seed=seed)
    train_texts, _, corpus = data.generate(
        "text", num_samples=num_sentences, num_held_out=max(20, num_sentences // 10), lexicon=lexicon, verbose=False,
        **{**spectre.CORPUS_SETTINGS, "words_per_class": None},
    )
    held_out, themes = corpus["held_out"], np.asarray(corpus["held_out_labels"])
    train_texts = train_texts + extra
    processor = build_text_processor(
        train_texts, spectre.TARGET_VOCAB_SIZE, spectre.SEQUENCE_LENGTH, tasks=("cloze",), mask_prob=spectre.MASK_PROB,
        random_seed=seed,
    )
    encoder = spectre.build_encoder(processor.vocab_size, padding_idx=processor.special.PAD)
    histories = {"filling masked tokens": spectre.train_mlm(encoder, processor, train_texts, held_out, data)}
    seq2seq = spectre.build_seq2seq(encoder, processor.vocab_size)
    histories["next token from the vector"] = spectre.train_decoder(seq2seq, processor, train_texts, held_out, data)

    vectors = spectre.sentence_vectors(encoder, processor, held_out)
    result = spectre.decode_vectors(seq2seq, processor, vectors)
    produced = spectre.generated_texts(processor, result)
    spectre.show_generation(held_out[: spectre.NUM_SHOWN], produced[: spectre.NUM_SHOWN])
    print(f"cached decoding vs full causal forward, max logit difference: {result['cache_difference']:.2e}")
    keep({MODEL_KEY: dict(encoder=encoder, seq2seq=seq2seq, processor=processor), WALK_KEY: None})

    emit_metrics(rebuilt_exactly=float(np.mean([one == other for one, other in zip(held_out, produced)])),
                 next_tokens_right=histories["next token from the vector"]["accuracy"][-1],
                 neighbour_shares_theme=spectre.neighbour_agreement(vectors, themes))
    emit_figure("What the vectors know", spectre.plot_themes(vectors, themes, list(corpus["theme_names"])),
                "Each dot is one held-out sentence, coloured by the theme it was drawn from. Nobody told the model about "
                "themes; sentences land together because they use the same words. Two dimensions can only show part of it, "
                "so read the neighbour score in the title too.")
    emit_figure("What gets lost", spectre.plot_words(spectre.word_recall(held_out, produced, lexicon)),
                "For each kind of word, how often the one in the sentence comes back out of its vector.")
    shown = spectre.NUM_SHOWN
    emit_figure("Out of the vector again", spectre.plot_generations(
        processor, [f"from the vector of: {text}" for text in held_out[:shown]], spectre.decode_vectors(seq2seq, processor, vectors[:shown]),
        "The darker a token, the surer the decoder was"), "Pale tokens are where the vector left it guessing.")
    emit_figure("What the encoder's attention passes", spectre.draw_encoder_gate(encoder, processor, held_out),
                "Left, by frequency; right, the same filter as weights over distances.")
    emit_figure("Training", spectre.plot_history(histories))


def explore() -> None:
    """Rebuild a typed sentence, and walk between two."""
    models = st.session_state[MODEL_KEY]
    encoder, seq2seq, processor = models["encoder"], models["seq2seq"], models["processor"]
    st.markdown("##### Walk from one sentence to another")
    st.caption("Both sentences become vectors; the decoder speaks from points on the line between them. A good space gives "
               "sensible sentences in the middle, not word soup. Words the model has never seen will be replaced.")
    columns = st.columns(2)
    first = columns[0].text_input("From", "the old sailor ties that rope on the pier at dawn.", key="sp_first")
    second = columns[1].text_input("To", "every young painter inspects another window near the station at noon.", key="sp_second")
    if st.button("Walk", key="sp_walk_button") and first.strip() and second.strip():
        hold({WALK_KEY: spectre.blend(encoder, seq2seq, processor, first, second)})
    walk = st.session_state.get(WALK_KEY)
    if walk is not None:
        shares, result = walk
        show_figure(spectre.plot_generations(
            processor, [f"{1 - share:.0%} first, {share:.0%} second" for share in shares], result, "The darker, the surer"
        ))


def render() -> None:
    intro(
        "How much of a sentence fits in one vector?",
        "An encoder first learns the language by filling in masked words. Then its output is averaged into a single vector, "
        "and a decoder has to say the sentence again from that vector alone. Held-out sentences combine known words in new "
        "ways, so getting them back means the vector carries content and not a memorized line.",
        ["Do sentences about the same thing get similar vectors, without being told?",
         "Which kinds of words survive, and where does the decoder start guessing?",
         "Walk between two sentences once a model is trained."],
    )
    settings, inside, results = page_sections()
    with settings:
        row = setting_row(st)
        mlm_steps = int(row.number_input("Masked-word steps", 1, 5000, spectre.MLM_STEPS, step=50, key="sp_mlm"))
        decoder_steps = int(row.number_input("Decoder steps", 1, 5000, spectre.DECODER_STEPS, step=50, key="sp_decoder"))
        num_sentences = int(row.number_input("Training sentences", 200, 20000, spectre.NUM_TRAIN_TEXTS, step=200, key="sp_sentences"))
        st.caption("The defaults take a minute or two.")
        with setting_row(st.expander("Model size and seed")):
            hidden = int(st.number_input("Hidden dim", 8, 256, spectre.HIDDEN_DIM, step=8, key="sp_hidden"))
            heads = int(st.number_input("Heads", 1, 16, spectre.NUM_HEADS, key="sp_heads"))
            seed = int(st.number_input("Seed", 0, 9999, 0, key="sp_seed"))
        extra_text = st.text_area("Extra training sentences, one per line", key="sp_extra")
        with st.expander("Edit the grammar's words"):
            st.caption("A sentence stays within one theme: determiner adjective agent verb determiner object place adverb.")
            table = st.data_editor(lexicon_table(), disabled=["theme", "class"], hide_index=True, num_rows="fixed", key="sp_words_editor")
    if hidden % heads:
        results.warning("Hidden dim must be divisible by the head count.")
        return
    with results:
        if not all(parse_words(words or "") for words in table["words"]):
            st.warning("Every word list needs at least one word.")
            return
        if page_job() is None:
            configure(hidden, heads, mlm_steps, decoder_steps)
        with inside:
            model_sections(
                "sp",
                {
                    "Encoder: sentence to vector": ModelView(lambda: spectre.build_encoder(spectre.TARGET_VOCAB_SIZE, 0)),
                    "Encoder and decoder: vector back to sentence": ModelView(
                        lambda: spectre.build_seq2seq(spectre.build_encoder(spectre.TARGET_VOCAB_SIZE, 0), spectre.TARGET_VOCAB_SIZE)
                    ),
                },
                {"The encoder": spectre.build_encoder, "The decoder added to it": spectre.build_seq2seq},
            )
        extra = [line.strip() for line in extra_text.splitlines() if line.strip()]
        run_panel("sp", train, read_lexicon(table), num_sentences, extra, seed, label="Train")
        if MODEL_KEY in st.session_state:
            explore()
