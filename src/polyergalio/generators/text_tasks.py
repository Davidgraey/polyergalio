"""
Text corpora, and tokenized training batches for text encoders and decoders.

The encoders are imported where they are used, so the other generators do not need sentencepiece or pandas.
"""
from __future__ import annotations

import tempfile
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import numpy as np

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import TextConfig
from polyergalio.generators.generator_constants import TextCorpus, TextTask

if TYPE_CHECKING:
    from polyergalio.encoders.text_encoders import TextProcessor
    from polyergalio.encoders.tokenizer import SentencePieceTokenizer

DEFAULT_CORPUS_SIZE = 1000
SEED_LIMIT = 2 ** 31


def fit_corpus_tokenizer(corpus: Sequence[str], vocab_size: int = 2000) -> SentencePieceTokenizer:
    """A SentencePiece tokenizer fitted on the corpus, with at most vocab_size tokens."""
    from polyergalio.encoders.tokenizer import SentencePieceTokenizer, fit_tokenizer

    with tempfile.TemporaryDirectory() as workdir:
        model_path = fit_tokenizer(
            list(corpus),
            model_prefix=str(Path(workdir) / "corpus_tokenizer"),
            vocab_size=vocab_size,
            hard_vocab_limit=False,
            character_coverage=1.0,
        )
        return SentencePieceTokenizer(model_path)


def build_text_processor(corpus: Sequence[str], vocab_size: int = 2000, max_seq_length: int = 64,
                         tokenizer: Optional[SentencePieceTokenizer] = None, **options) -> TextProcessor:
    """
    TextProcessor fitted on the corpus.

    Parameters
    ----------
    tokenizer : fitted on the corpus with vocab_size tokens when None
    options : further TextProcessor arguments
    """
    from polyergalio.encoders.text_encoders import TextProcessor

    tokenizer = fit_corpus_tokenizer(corpus, vocab_size) if tokenizer is None else tokenizer
    processor = TextProcessor(tokenizer, max_length=max_seq_length, **options)
    processor.fit(corpus)
    return processor


def render_passage(words: Sequence[str]) -> str:
    """A word list as one plain-English sentence."""
    return "the list today is: " + ", ".join(words) + "."


class TextGenerator(TaskGenerator):
    """
    Synthetic text, and tokenized training batches drawn from it or from given texts.

    Tasks
        corpus : X is a list of texts; y their theme's index, or a passage's word count; None for given texts
        reconstruction : X is [CLS] text [SEP] as padded token ids, y the same ids
        next_token : as reconstruction, y one position ahead of X
        the rest : TextProcessor's distortions; X is the distorted ids, y the labels, read where meta["target_mask"]

    Corpora
        sentences : clauses such as "the old sailor ties that rope on the pier at dawn", joined by conjunctions
        stories : one subject carrying out routines of eight steps, a sentence per step with a random place and time
        passages : "the list today is: ..." followed by words, the state text of the decision questions
    """

    def generate(self, config: TextConfig):
        meta = {}
        texts, y = config.texts, None
        if texts is None:
            count = DEFAULT_CORPUS_SIZE if config.num_samples is None else config.num_samples
            texts, y, meta = self.corpus(config, count)
        elif config.num_samples is not None:
            texts = [texts[i] for i in self.rng.integers(len(texts), size=config.num_samples)]
        texts = list(texts)

        if config.text_task == TextTask.CORPUS:
            X, shape = texts, f"{len(texts)} texts"
        else:
            X, y, batch = self.tokenized(config, texts)
            meta.update(batch)
            shape = f"X{X.shape}"
        meta["text_task"] = config.text_task.value
        if config.verbose:
            print(f"Text[{config.text_task.value}]: {shape}")
        return X, y, meta

    # --------------- tokenized ---------------

    def tokenized(self, config: TextConfig, texts: list[str]):
        processor = config.processor
        if processor is None:
            options = {"random_seed": int(self.rng.integers(SEED_LIMIT)), **config.processor_options}
            corpus = texts if config.texts is None else config.texts
            processor = build_text_processor(corpus, config.vocab_size, config.max_seq_length, **options)

        if config.text_task in (TextTask.RECONSTRUCTION, TextTask.NEXT_TOKEN):
            encoded = processor.encode(texts)
            X = encoded[processor.target]
            batch = {"attention_mask": encoded[f"{processor.target}_attention_mask"]}
            batch["target_mask"] = batch["attention_mask"].astype(bool)
            y = X
            if config.text_task == TextTask.NEXT_TOKEN:
                y = np.full_like(X, processor.special.PAD)
                y[:, :-1] = X[:, 1:]
                batch["target_mask"] = y != processor.special.PAD
        else:
            batch = processor.distort_batch(texts, config.text_task.value)
            X, y = batch.pop("input_ids"), batch.pop("labels")

        batch.update(texts=texts, processor=processor, vocab_size=processor.vocab_size, pad_id=processor.special.PAD)
        return X, y, batch

    # --------------- corpora ---------------

    def corpus(self, config: TextConfig, count: int) -> tuple[list[str], np.ndarray, dict]:
        """`count` texts, their labels, and a meta dict with the held-out texts and labels."""
        if config.corpus == TextCorpus.STORIES:
            train, held_out = self.stories(config, count)
        else:
            draw = self.sentence if config.corpus == TextCorpus.SENTENCES else self.passage
            pairs = self.unique(lambda: draw(config), count + config.num_held_out)
            train, held_out = pairs[:count], pairs[count:]
        meta = dict(
            corpus=config.corpus.value,
            held_out=[text for text, _ in held_out],
            held_out_labels=np.array([label for _, label in held_out], dtype=int),
            theme_names=tuple(config.lexicon.themes),
        )
        return [text for text, _ in train], np.array([label for _, label in train], dtype=int), meta

    def unique(self, draw: Callable[[], tuple[str, int]], count: int) -> list[tuple[str, int]]:
        """`count` different (text, label) draws."""
        found = {}
        for _ in range(100 * count):
            if len(found) == count:
                break
            text, label = draw()
            found[text] = label
        if len(found) < count:
            raise ValueError(f"only {len(found)} different texts found of {count}; allow more words or parts")
        return list(found.items())

    def pick(self, words: Sequence):
        return words[self.rng.integers(len(words))]

    def num_parts(self, config: TextConfig) -> int:
        return int(self.draw_lengths(1, config.min_parts, config.max_parts)[0])

    def sentence(self, config: TextConfig) -> tuple[str, int]:
        """One sentence and its theme's index."""
        lexicon = config.lexicon
        label = int(self.rng.integers(len(lexicon.themes)))
        theme = tuple(lexicon.themes.values())[label]
        words = []
        for part in range(self.num_parts(config)):
            if part:
                words.append(self.pick(lexicon.conjunctions))
            words += [
                self.pick(lexicon.determiners), self.pick(lexicon.adjectives), self.pick(theme.agents),
                self.pick(theme.verbs), self.pick(lexicon.determiners), self.pick(theme.objects),
                self.pick(theme.places), self.pick(lexicon.adverbs),
            ]
        return " ".join(words) + ".", label

    def passage(self, config: TextConfig) -> tuple[str, int]:
        """One word list and its length."""
        size = self.num_parts(config)
        return render_passage(self.rng.choice(config.lexicon.items()[:config.num_items], size=size)), size

    def stories(self, config: TextConfig, count: int) -> tuple[list, list]:
        """Training and held-out (story, theme index) pairs, no subject in both."""
        lexicon = config.lexicon
        themes = tuple(lexicon.themes.values())
        if config.max_parts > min(len(theme.routines) for theme in themes):
            raise ValueError("a story cannot have more parts than its theme has routines")
        subjects = [
            (f"{determiner} {adjective} {agent}", label)
            for label, theme in enumerate(themes)
            for determiner, adjective, agent in product(lexicon.determiners, lexicon.adjectives, theme.agents)
        ]
        subjects = [subjects[i] for i in self.rng.permutation(len(subjects))]
        reserved = int(np.ceil(len(subjects) * config.num_held_out / (count + config.num_held_out)))

        def tell(cast: list) -> tuple[str, int]:
            subject, label = self.pick(cast)
            routines = themes[label].routines
            order = self.rng.permutation(len(routines))[:self.num_parts(config)]
            sentences = [
                f"{subject} {step} {self.pick(themes[label].places)} {self.pick(lexicon.adverbs)}."
                for index in order for step in routines[index]
            ]
            return " ".join(sentences), label

        train = self.unique(lambda: tell(subjects[reserved:]), count)
        return train, self.unique(lambda: tell(subjects[:reserved]), config.num_held_out)
