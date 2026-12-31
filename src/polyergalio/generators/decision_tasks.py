from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import DecisionConfig
from polyergalio.generators.generator_constants import DecisionFormat
from polyergalio.generators.text_tasks import fit_corpus_tokenizer, render_passage
from polyergalio.models.constants import CLS_ID, DECISION_TYPES, MARK_ID, PAD_ID, SEP_ID, TOKEN_OFFSET

INSTRUCTIONS = {
    DECISION_TYPES.BINARY: "does the list mention {query}?",
    DECISION_TYPES.CHOICE: "which of these words is in the list?",
    DECISION_TYPES.SCORE: "how many times does {query} appear in the list?",
}


@dataclass
class Question:
    """
    Parameters
    ----------
    query : the item asked about, None for CHOICE
    candidates : the option items of a CHOICE, empty otherwise
    state : the items the question is about
    answer : index of the correct option
    """
    kind: DECISION_TYPES
    query: object
    candidates: list
    state: list
    answer: int


def build_decision_sequence(header: list, options: list[list], state: list, max_len: Optional[int] = None) -> tuple[list, list, list]:
    """
    Lay out one decision question as
        [CLS] header [SEP] [MARK] option0 [MARK] option1 ... [SEP] state [SEP]

    Parameters
    ----------
    header : token ids for the question type and instructions
    options : token ids per option, in answer-index order
    state : token ids for the serialized state
    max_len : truncate the state so the sequence fits, if given

    Returns
    -------
    ids, the position of each option's MARK_ID, and the exclusive end of
    each option's span (the next option's MARK_ID, or the trailing SEP_ID
    for the last one)
    """
    ids = [CLS_ID, *header, SEP_ID]
    markers, ends = [], []
    for option in options:
        markers.append(len(ids))
        ids.extend([MARK_ID, *option])
        ends.append(len(ids))
    ids.append(SEP_ID)
    room = len(state) if max_len is None else max(0, max_len - len(ids) - 1)
    ids.extend([*state[:room], SEP_ID])
    return ids, markers, ends


def instruction_texts(items: Sequence[str], num_levels: int = 4) -> list[str]:
    """Every header and fixed option the text questions can use over these items, for fitting a tokenizer."""
    headers = [f"{kind.name.lower()} {text.format(query=item)}" for kind, text in INSTRUCTIONS.items() for item in items]
    return [*dict.fromkeys(headers), "false", "true", *(str(level) for level in range(num_levels))]


class DecisionGenerator(TaskGenerator):
    """
    Typed decision questions for validating an encoder-only system-one head.

        BINARY : whether the query appears in the state, options [false, true]
        CHOICE : which of num_choices options appears in the state
        SCORE : how many times the query appears, as one of num_levels ordered levels

    X is the padded token ids and y the answer option index. meta carries DecisionBlock's forward kwargs
    (marker_pos, marker_end, token_mask and decisiontypes) and attention_mask.
    """

    def generate(self, config: DecisionConfig):
        text = config.decision_format == DecisionFormat.TEXT
        rows, answers, decisiontypes, meta = self.text_rows(config) if text else self.token_rows(config)
        X, layout = self.pack_rows(rows, meta["pad_id"], config.row_length)
        meta.update(layout, decisiontypes=decisiontypes, decision_format=config.decision_format.value)
        if config.verbose:
            names = [kind.name for kind in config.decision_types]
            print(f"Decision[{config.decision_format.value}]: X{X.shape}, options up to {layout['token_mask'].shape[1]}, types={names}")
        return X, answers, meta

    # --------------- questions ---------------

    def state_without(self, items: NDArray, excluded: list, length: int) -> list:
        return list(self.rng.choice(np.setdiff1d(items, excluded), size=length))

    def plant(self, state: list, item, copies: int) -> list:
        for _ in range(copies):
            state.insert(int(self.rng.integers(0, len(state) + 1)), item)
        return state

    def question(self, kind: DECISION_TYPES, items: NDArray, length: int, config: DecisionConfig) -> Question:
        """One question over `items`, its answer planted in a state of `length` other items."""
        if kind == DECISION_TYPES.CHOICE:
            candidates = list(self.rng.choice(items, size=config.num_choices, replace=False))
            answer = int(self.rng.integers(config.num_choices))
            state = self.plant(self.state_without(items, candidates, length), candidates[answer], 1)
            return Question(kind, None, candidates, state, answer)

        query = self.rng.choice(items)
        state = self.state_without(items, [query], length)
        answer = int(self.rng.integers(config.num_levels if kind == DECISION_TYPES.SCORE else 2))
        return Question(kind, query, [], self.plant(state, query, answer), answer)

    def questions(self, items: NDArray, config: DecisionConfig) -> list[Question]:
        if len(items) <= config.num_choices:
            raise ValueError("there must be more items than num_choices so non-answers can be kept out of the state")
        lengths = self.draw_lengths(config.num_samples, config.min_seq_length, config.max_seq_length)
        type_ids = [kind.value for kind in config.decision_types]
        kinds = self.rng.choice(type_ids, size=config.num_samples)
        return [self.question(DECISION_TYPES(int(kind)), items, int(length), config)
                for kind, length in zip(kinds, lengths)]

    # --------------- formats ---------------

    def token_rows(self, config: DecisionConfig):
        """
        Rows of planted ids, no tokenizer involved. meta["words"] maps the type names, false/true and level labels
        to the ids standing in for them.
        """
        names = [*(kind.name.lower() for kind in DECISION_TYPES), "false", "true",
                 *(f"level_{i}" for i in range(config.num_levels))]
        words = {name: TOKEN_OFFSET + i for i, name in enumerate(names)}
        items = np.arange(config.vocab_size) + TOKEN_OFFSET + len(words)
        questions = self.questions(items, config)

        fixed_options = {
            DECISION_TYPES.BINARY: [[words["false"]], [words["true"]]],
            DECISION_TYPES.SCORE: [[words[f"level_{i}"]] for i in range(config.num_levels)],
        }
        rows = []
        for question in questions:
            header = [words[question.kind.name.lower()]]
            if question.query is not None:
                header.append(int(question.query))
            options = fixed_options.get(question.kind, [[item] for item in question.candidates])
            rows.append(build_decision_sequence(header, options, question.state))
        meta = dict(
            words=words,
            item_offset=int(items[0]),
            vocab_size=int(items[-1]) + 1,
            pad_id=PAD_ID,
            cls_id=CLS_ID,
            sep_id=SEP_ID,
            mark_id=MARK_ID,
        )
        return rows, *self.answers(questions), meta

    def text_rows(self, config: DecisionConfig):
        """English questions about a word list, through TokenSequenceBuilder. meta["questions"] holds their parts."""
        from polyergalio.encoders.tokenizer import TokenSequenceBuilder

        items = np.array(config.lexicon.items()[:config.num_items])
        questions = self.questions(items, config)
        passages = [render_passage(question.state) for question in questions]
        tokenizer = config.tokenizer
        if tokenizer is None:
            tokenizer = fit_corpus_tokenizer(passages + instruction_texts(items, config.num_levels), config.tokenizer_size)
        builder = TokenSequenceBuilder(tokenizer)

        rows, described = [], []
        for question, passage in zip(questions, passages):
            instructions = INSTRUCTIONS[question.kind].format(query=question.query)
            candidates = [str(item) for item in question.candidates]
            if question.kind == DECISION_TYPES.BINARY:
                row = builder.build_binary_decision(instructions, passage)
            elif question.kind == DECISION_TYPES.CHOICE:
                row = builder.build_choice_decision(instructions, candidates, passage)
            else:
                row = builder.build_score_decision(instructions, config.num_levels, passage)
            rows.append(row)
            described.append(dict(type=question.kind.name.lower(), instructions=instructions, options=candidates,
                                  state=passage, answer=question.answer))
        meta = dict(
            questions=described,
            tokenizer=tokenizer,
            items=tuple(str(item) for item in items),
            vocab_size=tokenizer.get_vocab_size(),
            pad_id=tokenizer.special_tokens.PAD,
        )
        return rows, *self.answers(questions), meta

    def answers(self, questions: list[Question]) -> tuple[NDArray, NDArray]:
        """(n,) answer option indices and (n,) DECISION_TYPES values."""
        return (np.array([question.answer for question in questions], dtype=int),
                np.array([question.kind.value for question in questions], dtype=int))

    def pack_rows(self, rows: list, pad_id: int, row_length: Optional[int]) -> tuple[NDArray, dict]:
        """
        Pad (ids, marker positions, marker ends) rows to row_length and to the widest option count.

        Returns
        -------
        (n, width) ids, and the attention mask and marker arrays
        """
        width = max(len(ids) for ids, _, _ in rows)
        if row_length is not None:
            if width > row_length:
                raise ValueError(f"the longest question has {width} tokens, more than row_length {row_length}")
            width = row_length
        num_options = max(len(positions) for _, positions, _ in rows)
        X = np.full((len(rows), width), pad_id, dtype=int)
        marker_pos, marker_end = (np.zeros((len(rows), num_options), dtype=int) for _ in range(2))
        token_mask = np.zeros((len(rows), num_options), dtype=bool)
        for i, (ids, positions, ends) in enumerate(rows):
            X[i, :len(ids)] = ids
            marker_pos[i, :len(positions)] = positions
            marker_end[i, :len(ends)] = ends
            token_mask[i, :len(positions)] = True
        return X, dict(attention_mask=X != pad_id, marker_pos=marker_pos, marker_end=marker_end, token_mask=token_mask)
