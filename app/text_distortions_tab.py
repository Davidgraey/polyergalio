"""Token distortions page: the damage done to text so that a model can learn by repairing it."""

import html

import streamlit as st
import text_distortions_example as distortions
from common import intro, page_sections, run_panel, setting_row
from page_runs import keep
from model_view import ModelView, model_sections
from polyergalio.encoders.text_encoders import TextProcessor
from polyergalio.encoders.tokenizer import SentencePieceTokenizer
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.text_tasks import build_text_processor

HIGHLIGHT_STYLE = "background:#ffe08a; color:#1a1a1a; padding:0.1em 0.3em; border-radius:0.35em; font-weight:600;"
DATA_KEY = "td_data"
DIAGRAM = [
    ("Your sentences", "Tokenizer: text to token ids"),
    ("Tokenizer: text to token ids", "TextProcessor: damage some tokens"),
    ("TextProcessor: damage some tokens", "Damaged ids: what the model sees"),
    ("TextProcessor: damage some tokens", "Target mask: where it is asked"),
    ("Tokenizer: text to token ids", "Labels: the original ids"),
]
WHY = {
    "cloze": "BERT's task. The surrounding words have to give the missing one away.",
    "replaced_token": "ELECTRA's task. Every word is under suspicion, so every position teaches something.",
    "span_boundary": "SpanBERT's task. A whole phrase is gone and must be rebuilt from its two edges.",
    "token_deletion": "BART's task. Nothing marks the gap; the sentence just stops making sense there.",
    "text_infilling": "BART's task. One mask may hide any number of tokens, even none.",
    "next_sentence": "BERT's second task. The answer sits on the first token, which has to read both sentences.",
}


def run(corpus: list, task_names: list, vocab_size: int, max_length: int, seed: int, num_shown: int, options: dict) -> None:
    """Fit a tokenizer and TextProcessor on the corpus, then keep each task's distorted lines for render() to lay out."""
    data = RandomDatasetGenerator(random_seed=seed)
    processor = build_text_processor(corpus, vocab_size, max_length, random_seed=seed, **options)
    print(f"fitted a {processor.vocab_size}-token vocabulary on {len(corpus)} lines")
    sentences = corpus[:num_shown]
    keep({DATA_KEY: dict(
        original=distortions.original_lines(data, processor, sentences),
        by_task={name: distortions.text_rows(data, processor, name, sentences) for name in task_names},
    )})


def highlighted(tokens: list) -> str:
    """Inline HTML for one sentence, with what the model has to find or fill highlighted."""
    return " ".join(
        f'<mark style="{HIGHLIGHT_STYLE}">{html.escape(piece)}</mark>' if is_target else html.escape(piece)
        for piece, is_target in tokens
    )


def render() -> None:
    intro(
        "How do you get lessons out of plain text?",
        "Damage a sentence on purpose and ask for the repair: the text is its own answer sheet. Each way of damaging it "
        "teaches something else, from guessing a word to noticing that one is missing.",
        ["Highlighted tokens are what the model has to find or fill.",
         "Token deletion highlights the position after the gap: that is where the sentence breaks.",
         "Raise a probability until you could not solve it yourself."],
    )
    settings, inside, results = page_sections()
    names = [task.value for task in distortions.TASKS]
    with settings:
        tasks = st.multiselect("Tasks", names, default=names, key="td_tasks")
        row = setting_row(st)
        num_shown = int(row.number_input("Sentences per task", 1, 10, 2, key="td_shown"))
        options = dict(
            mask_prob=row.slider("Mask probability", 0.0, 1.0, 0.15, 0.05, key="td_mask_prob"),
            replace_prob=row.slider("Replace probability", 0.0, 1.0, 0.15, 0.05, key="td_replace_prob"),
            delete_prob=row.slider("Delete probability", 0.0, 1.0, 0.15, 0.05, key="td_delete_prob"),
            infill_prob=row.slider("Infill probability", 0.0, 1.0, 0.3, 0.05, key="td_infill_prob"),
        )
        with setting_row(st.expander("Spans and tokenizer")):
            options.update(
                span_geometric_p=float(st.number_input("Span geometric p", 0.05, 1.0, 0.2, step=0.05, key="td_span_p")),
                max_span_length=int(st.number_input("Longest span", 1, 30, 10, key="td_span_len")),
                infill_poisson_lambda=float(st.number_input("Mean infilled span", 0.5, 20.0, 3.0, step=0.5, key="td_infill_lambda")),
            )
            vocab_size = int(st.number_input("Vocabulary", 50, 2000, distortions.VOCAB_SIZE, step=50, key="td_vocab"))
            max_length = int(st.number_input("Longest sequence", 8, 256, distortions.MAX_LENGTH, step=8, key="td_maxlen"))
            seed = int(st.number_input("Seed", 0, 9999, distortions.RANDOM_SEED, key="td_seed"))
        corpus_text = st.text_area(
            "Your text, one sentence per line", value="\n".join(dict.fromkeys(distortions.CORPUS)), height=160, key="td_corpus"
        )
    corpus = [line.strip() for line in corpus_text.splitlines() if line.strip()]
    if not tasks or not corpus:
        results.warning("Choose at least one task and enter at least one line of text.")
        return
    with inside:
        model_sections(
            "td",
            {"Text to lesson": ModelView(steps=DIAGRAM)},
            {"The text processor": build_text_processor},
            (TextProcessor, SentencePieceTokenizer),
        )
    with results:
        run_panel("td", run, corpus, tasks, vocab_size, max_length, seed, num_shown, options, label="Distort")
        if DATA_KEY not in st.session_state:
            return
        data = st.session_state[DATA_KEY]
        st.markdown("##### Original")
        for line in data["original"]:
            st.markdown(html.escape(line))
        for name, rows in data["by_task"].items():
            with st.container(border=True):
                st.markdown(f"##### {name}: {distortions.QUESTIONS[distortions.TextTask(name)]}")
                st.caption(WHY[name])
                for tokens in rows:
                    st.markdown(highlighted(tokens), unsafe_allow_html=True)
