"""
Streamlit app for the polyergalio examples, one page per idea, grouped by what the ideas are for.

Run: streamlit run app/streamlit_app.py
"""

import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
for folder in (APP_DIR.parent / "src", APP_DIR.parent / "examples", APP_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st
from common import keep_settings
from page_runs import enter_page
from streamlit import config


@dataclass(frozen=True)
class Page:
    """module is imported when the page is first opened; question is what the start page says about it."""

    title: str
    module: str
    question: str


CONCEPTS = {
    "Explain a prediction": (
        "Models that can be read, and ways to share out the credit.",
        [
            Page("Relative weights", "relative_weights_tab", "How much of the fit belongs to each predictor?"),
            Page("SCG regression", "scg_regression_tab", "What does a linear model lean on, and why did it say that?"),
            Page("Boosted trees", "tree_models_tab", "Can a model bend and still be read?"),
        ],
    ),
    "Find structure": (
        "Groups and directions nobody labelled.",
        [
            Page("Self-organizing maps", "clustering_tab", "What groups are in here, and what makes each one a group?"),
            Page("Clustering layers", "clustering_layers_tab", "Can a cluster be a layer?"),
            Page("Incremental SVD", "incremental_svd_tab", "Which directions does the data vary in, learned from a stream?"),
            Page("Mixture autoencoder", "mixture_autoencoder_tab", "Can a model sort data and make more of it at once?"),
        ],
    ),
    "Read a sequence": (
        "What attention and its relatives look at.",
        [
            Page("Spectral filters", "spectral_filters_tab", "What does a sequence layer read, and is it the right thing?"),
            Page("Frequency domain attention", "frequency_attention_tab", "Can a layer look near and far at the same time?"),
            Page("Pooled attention", "spectre_pooled_tab", "How should a sequence become one vector?"),
        ],
    ),
    "Learn from text": (
        "Lessons made out of plain sentences.",
        [
            Page("Token distortions", "text_distortions_tab", "How do you get lessons out of plain text?"),
            Page("Sentence vectors", "spectre_tab", "How much of a sentence fits in one vector?"),
        ],
    ),
    "Language modeling": (
        "Small models that write stories, one for each way of looking back.",
        [
            Page("Causal mechanisms", "language_models_tab", "Same model, same stories: what changes when only the way of looking back does?"),
        ],
    ),
    "Decide and route": (
        "Choosing an answer, and choosing who gives it.",
        [
            Page("System-one decisions", "system_one_tab", "Can one glance be enough, and does it know when it is not?"),
            Page("Mixture of experts", "moe_routing_tab", "Who does what in a mixture of experts?"),
        ],
    ),
    "Look ahead": (
        "Predicting more than the next token.",
        [
            Page("Multi-token prediction", "mtp_tab", "How far ahead can a model see?"),
            Page("Speculative generation", "speculative_tab", "Can guessing ahead be faster without changing the answer?"),
            Page("World model", "world_model_tab", "Can a network carry a world around in its head?"),
        ],
    ),
    "Generate from noise": (
        "Noise as a tool, a measure of doubt, and a starting point.",
        [
            Page("Noise layers", "noise_layers_tab", "Why would anyone add noise to a network on purpose?"),
            Page("Residual head", "residual_head_tab", "When a denoiser is unsure, what should it do about it?"),
            Page("Diffusion layers", "diffusion_layers_tab", "How does noise become a sequence, step by step?"),
        ],
    ),
    "Train together": (
        "One model on several machines.",
        [
            Page("Distributed training", "orchestration_tab", "What do machines say to each other when they train one model?"),
        ],
    ),
}


def open_page(page: Page):
    """A callable Streamlit runs when the page is chosen, so only the open page is imported and drawn."""

    def draw() -> None:
        enter_page(page.module)
        st.title(page.title)
        import_module(page.module).render()

    draw.__name__ = page.module
    return draw


def build_pages() -> dict[str, list]:
    """Streamlit pages by concept, with the start page first."""
    pages = {
        concept: [st.Page(open_page(page), title=page.title, url_path=page.module.removesuffix("_tab")) for page in members]
        for concept, (_, members) in CONCEPTS.items()
    }

    def overview() -> None:
        enter_page("start")
        st.title("polyergalio, by idea")
        st.markdown(
            "Every page trains a small model on made-up data whose right answer is known, then opens the model up. Each "
            "starts with the question it answers and what to look for, and each figure says how to read it."
        )
        for concept, (blurb, members) in CONCEPTS.items():
            with st.container(border=True):
                st.markdown(f"#### {concept}\n{blurb}")
                for target, page in zip(pages[concept], members):
                    link, question = st.columns([1, 3])
                    link.page_link(target)
                    question.markdown(page.question)

    return {"": [st.Page(overview, title="Start here", url_path="start", default=True)], **pages}


def main() -> None:
    st.set_page_config(page_title="polyergalio examples", layout="wide")
    config.set_option("global.disableWidgetStateDuplicationWarning", True)
    keep_settings()
    st.navigation(build_pages()).run()


if __name__ == "__main__":
    main()
