import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import SequenceConfig
from polyergalio.generators.generator_constants import SequenceTask
from polyergalio.models.activations import softmax
from polyergalio.models.constants import BOS_ID, EOS_ID, PAD_ID, TOKEN_OFFSET

NUM_DIGITS = 10


class SequenceGenerator(TaskGenerator):
    """
    Sequence tasks for transformer encoders and decoders.

    Token to token, for an encoder and decoder. X is the encoder input and y the decoder target, both closed by
    EOS_ID; meta["decoder_input"] is y shifted right behind BOS_ID, for teacher forcing.
        copy, reverse, sort : the content as it is, reversed, or ascending
        cipher : every token substituted by one fixed permutation
        add : two num_digits-digit numbers around a separator; y is the sum's digits

    Token prediction, for an encoder or a causal decoder. y is the rule's answer at each position, read where
    meta["scored"].
        keyed_cipher : one key token names the cipher; y is that cipher of the token `lag` positions back
        chain : each token is a fixed permutation of the one before; y is the token meant to come next
        keyed_chain : as chain, a leading key token naming the permutation
        words : dictionary words joined at random; y is the next token, scored where the word determines it

    Features, X of shape (samples, length, num_features).
        shift : y is X `lag` positions back
        smooth : y is the mean over a window of positions
        mean : y is the sequence mean, or the running mean when causal
        similar : y is the average of all positions weighted by softmax similarity
        marker : one position carries marker_value; y is 1 if it lies in the first half, (samples,)

    meta["padding_mask"] marks the real positions of X. For the token tasks meta["num_tokens"] is the embedding
    size that covers every id.
    """

    def generate(self, config: SequenceConfig):
        task = config.sequence_task
        X, y, meta = {
            SequenceTask.COPY: self.sequence_to_sequence,
            SequenceTask.REVERSE: self.sequence_to_sequence,
            SequenceTask.SORT: self.sequence_to_sequence,
            SequenceTask.CIPHER: self.sequence_to_sequence,
            SequenceTask.ADD: self.sequence_to_sequence,
            SequenceTask.KEYED_CIPHER: self.keyed_cipher,
            SequenceTask.CHAIN: self.chain,
            SequenceTask.KEYED_CHAIN: self.chain,
            SequenceTask.WORDS: self.words,
            SequenceTask.SHIFT: self.features,
            SequenceTask.SMOOTH: self.features,
            SequenceTask.MEAN: self.features,
            SequenceTask.SIMILAR: self.features,
            SequenceTask.MARKER: self.marker,
        }[task](config)
        meta["sequence_task"] = task.value
        if config.verbose:
            print(f"Sequence[{task.value}]: X{X.shape}, y{y.shape}")
        return X, y, meta

    # --------------- token to token ---------------

    def sequence_to_sequence(self, config: SequenceConfig):
        if config.token_offset < TOKEN_OFFSET:
            raise ValueError(f"{config.sequence_task.value} uses special tokens, so token_offset must be at least {TOKEN_OFFSET}")
        if config.sequence_task == SequenceTask.ADD:
            sources, targets, planted = self.addition_pairs(config)
        else:
            sources, targets, planted = self.transform_pairs(config)
        X, y, meta = self.pack_pairs(sources, targets)
        meta.update(
            vocab_size=config.vocab_size,
            num_tokens=config.token_offset + config.vocab_size,
            token_offset=config.token_offset,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            **planted,
        )
        return X, y, meta

    def transform_pairs(self, config: SequenceConfig) -> tuple[list, list, dict]:
        """Random content sequences, plus the copy/reverse/sort/cipher target for each."""
        task, first = config.sequence_task, config.token_offset
        lengths = self.draw_lengths(config.num_samples, config.min_seq_length, config.max_seq_length)
        rule = config.rule
        if task == SequenceTask.CIPHER and rule is None:
            rule = self.rng.permutation(config.vocab_size) + first

        transform = {
            SequenceTask.COPY: lambda tokens: tokens,
            SequenceTask.REVERSE: lambda tokens: tokens[::-1],
            SequenceTask.SORT: np.sort,
            SequenceTask.CIPHER: lambda tokens: rule[tokens - first],
        }[task]
        sources = [self.rng.integers(first, first + config.vocab_size, size=length) for length in lengths]
        targets = [transform(tokens) for tokens in sources]
        return sources, targets, {"rule": rule} if task == SequenceTask.CIPHER else {}

    def addition_pairs(self, config: SequenceConfig) -> tuple[list, list, dict]:
        """`a`, a separator and `b` in digit tokens; the sum has one more digit to hold a carry."""
        if config.vocab_size < NUM_DIGITS + 1:
            raise ValueError(f"add needs vocab_size >= {NUM_DIGITS + 1} ({NUM_DIGITS} digits + separator)")
        digits, first = config.num_digits, config.token_offset
        separator = first + NUM_DIGITS
        a_values = self.rng.integers(0, 10 ** digits, size=config.num_samples)
        b_values = self.rng.integers(0, 10 ** digits, size=config.num_samples)
        sums = a_values + b_values

        def digit_tokens(value: int, width: int) -> list:
            return [first + int(digit) for digit in str(value).zfill(width)]

        sources = [digit_tokens(a, digits) + [separator] + digit_tokens(b, digits) for a, b in zip(a_values, b_values)]
        targets = [digit_tokens(total, digits + 1) for total in sums]
        return sources, targets, dict(operands=np.stack([a_values, b_values], axis=1), sums=sums)

    def pack_pairs(self, sources: list, targets: list) -> tuple[NDArray, NDArray, dict]:
        """
        Pad token lists to a common width, closed by EOS_ID.

        Returns
        -------
        encoder input and decoder target, (n, width), and a meta dict with the decoder input, the padding masks
        and the lengths, EOS_ID included
        """
        n = len(sources)
        source_lengths = np.array([len(source) + 1 for source in sources])
        target_lengths = np.array([len(target) + 1 for target in targets])
        width = max(source_lengths.max(), target_lengths.max())
        encoder_input, decoder_input, decoder_target = (np.full((n, width), PAD_ID, dtype=int) for _ in range(3))
        for i, (source, target) in enumerate(zip(sources, targets)):
            encoder_input[i, :len(source) + 1] = [*source, EOS_ID]
            decoder_input[i, :len(target) + 1] = [BOS_ID, *target]
            decoder_target[i, :len(target) + 1] = [*target, EOS_ID]

        meta = dict(
            decoder_input=decoder_input,
            padding_mask=self.length_mask(source_lengths, width),
            decoder_padding_mask=self.length_mask(target_lengths, width),
            source_lengths=source_lengths,
            target_lengths=target_lengths,
        )
        return encoder_input, decoder_target, meta

    # --------------- token prediction ---------------

    def length_mask(self, lengths: NDArray, width: int) -> NDArray:
        return np.arange(width)[None] < lengths[:, None]

    def finish_prediction(self, tokens: NDArray, answers: NDArray, scored: NDArray, lengths: NDArray,
                          config: SequenceConfig, num_tokens: int, **planted) -> tuple[NDArray, NDArray, dict]:
        """Pad tokens past each length and blank the answers that are not scored."""
        padding_mask = self.length_mask(lengths, tokens.shape[1])
        if not padding_mask.all() and config.token_offset <= PAD_ID:
            raise ValueError("sequences of different lengths need token_offset above PAD_ID")
        scored = scored & padding_mask
        meta = dict(
            padding_mask=padding_mask,
            scored=scored,
            lengths=lengths,
            vocab_size=config.vocab_size,
            num_tokens=num_tokens,
            token_offset=config.token_offset,
            pad_id=PAD_ID,
            **planted,
        )
        return np.where(padding_mask, tokens, PAD_ID), np.where(scored, answers, PAD_ID), meta

    def draw_ciphers(self, config: SequenceConfig) -> NDArray:
        """(num_keys, vocab_size) one permutation of the content ids per key."""
        if config.rule is not None:
            return np.asarray(config.rule)
        return config.token_offset + np.stack([self.rng.permutation(config.vocab_size) for _ in range(config.num_keys)])

    def keyed_cipher(self, config: SequenceConfig):
        """Random symbols and one key, whose id is token_offset + vocab_size + key."""
        count, width = config.num_samples, config.max_seq_length
        first, first_key = config.token_offset, config.token_offset + config.vocab_size
        rule = self.draw_ciphers(config)
        rows = np.arange(count)
        tokens = self.rng.integers(first, first_key, size=(count, width))
        keys = self.rng.integers(len(rule), size=count)
        lengths = self.draw_lengths(count, config.min_seq_length, width)
        positions = self.rng.integers(lengths) if config.random_key_position else np.zeros(count, dtype=int)
        tokens[rows, positions] = first_key + keys

        source = np.roll(tokens, config.lag, axis=1)
        scored = (tokens < first_key) & (source < first_key)
        scored[:, :config.lag] = False
        answers = rule[keys[:, None], np.minimum(source - first, config.vocab_size - 1)]
        return self.finish_prediction(tokens, answers, scored, lengths, config, first_key + len(rule),
                                      rule=rule, keys=keys, key_positions=positions)

    def chain(self, config: SequenceConfig):
        """Tokens that follow a permutation of the token before, each replaced at random with noise_probability."""
        count, width = config.num_samples, config.max_seq_length
        first, size = config.token_offset, config.vocab_size
        keyed = config.sequence_task == SequenceTask.KEYED_CHAIN
        if keyed:
            rule = self.draw_ciphers(config)
            ciphers, keys = rule, self.rng.integers(len(rule), size=count)
        else:
            rule = first + self.rng.permutation(size) if config.rule is None else np.asarray(config.rule)
            ciphers, keys = rule[None], np.zeros(count, dtype=int)

        start = int(keyed)
        tokens = np.empty((count, width), dtype=int)
        tokens[:, 0] = first + size + keys
        if start < width:
            tokens[:, start] = self.rng.integers(first, first + size, size=count)
        for t in range(start + 1, width):
            noise = self.rng.random(count) < config.noise_probability
            tokens[:, t] = np.where(noise, self.rng.integers(first, first + size, size=count),
                                    ciphers[keys, tokens[:, t - 1] - first])

        lengths = self.draw_lengths(count, config.min_seq_length, width)
        answers = ciphers[keys[:, None], np.minimum(tokens - first, size - 1)]
        scored = self.length_mask(lengths - 1, width)
        scored[:, :start] = False
        planted = dict(rule=rule, keys=keys) if keyed else dict(rule=rule)
        return self.finish_prediction(tokens, answers, scored, lengths, config,
                                      first + size + (len(rule) if keyed else 0), **planted)

    def draw_dictionary(self, config: SequenceConfig) -> list[NDArray]:
        """num_words random words, no two starting with the same pair of tokens."""
        if config.min_word_length < 2 or config.num_words > config.vocab_size ** 2:
            raise ValueError("words need at least two tokens each and num_words <= vocab_size ** 2")
        words, prefixes = [], set()
        while len(words) < config.num_words:
            length = self.rng.integers(config.min_word_length, config.max_word_length + 1)
            word = config.token_offset + self.rng.integers(config.vocab_size, size=length)
            if tuple(word[:2]) not in prefixes:
                prefixes.add(tuple(word[:2]))
                words.append(word)
        return words

    def words(self, config: SequenceConfig):
        """
        Dictionary words in random order, cut to length. A word's first two tokens determine the rest of it.

        meta["occurrence"] counts the word each token belongs to within its sequence, meta["letter"] is the
        token's position within that word.
        """
        rule = self.draw_dictionary(config) if config.rule is None else config.rule
        count, width = config.num_samples, config.max_seq_length
        tokens, occurrence, letter = (np.empty((count, width), dtype=int) for _ in range(3))
        for row in range(count):
            chosen, filled = [], 0
            while filled < width:
                chosen.append(rule[self.rng.integers(len(rule))])
                filled += len(chosen[-1])
            sizes = [len(word) for word in chosen]
            tokens[row] = np.concatenate(chosen)[:width]
            occurrence[row] = np.repeat(np.arange(len(chosen)), sizes)[:width]
            letter[row] = np.concatenate([np.arange(size) for size in sizes])[:width]

        lengths = self.draw_lengths(count, config.min_seq_length, width)
        scored = self.length_mask(lengths - 1, width)
        scored[:, :-1] &= (occurrence[:, :-1] == occurrence[:, 1:]) & (letter[:, :-1] >= 1)
        return self.finish_prediction(tokens, np.roll(tokens, -1, axis=1), scored, lengths, config,
                                      config.token_offset + config.vocab_size,
                                      rule=rule, occurrence=occurrence, letter=letter)

    # --------------- features ---------------

    def draw_features(self, config: SequenceConfig) -> tuple[NDArray, NDArray, NDArray]:
        """Normal features (samples, length, num_features), the lengths and the padding mask."""
        count, width = config.num_samples, config.max_seq_length
        X = self.rng.normal(size=(count, width, config.num_features))
        lengths = self.draw_lengths(count, config.min_seq_length, width)
        return X, lengths, self.length_mask(lengths, width)

    def features(self, config: SequenceConfig):
        X, lengths, padding_mask = self.draw_features(config)
        X = X * padding_mask[..., None]
        y = {
            SequenceTask.SHIFT: self.shift,
            SequenceTask.SMOOTH: self.smooth,
            SequenceTask.MEAN: self.mean,
            SequenceTask.SIMILAR: self.similar,
        }[config.sequence_task](X, lengths, padding_mask, config)
        return X, y * padding_mask[..., None], dict(padding_mask=padding_mask, lengths=lengths)

    def shift(self, X: NDArray, lengths: NDArray, padding_mask: NDArray, config: SequenceConfig) -> NDArray:
        y = np.zeros_like(X)
        y[:, config.lag:] = X[:, :max(X.shape[1] - config.lag, 0)]
        return y

    def smooth(self, X: NDArray, lengths: NDArray, padding_mask: NDArray, config: SequenceConfig) -> NDArray:
        """Window mean with zeros past the ends, centred, or trailing when causal."""
        before = config.window - 1 if config.causal else config.window // 2
        padded = np.pad(X, ((0, 0), (before, config.window - 1 - before), (0, 0)))
        return sum(padded[:, i:i + X.shape[1]] for i in range(config.window)) / config.window

    def mean(self, X: NDArray, lengths: NDArray, padding_mask: NDArray, config: SequenceConfig) -> NDArray:
        if config.causal:
            return np.cumsum(X, axis=1) / np.arange(1, X.shape[1] + 1)[None, :, None]
        return np.broadcast_to(X.sum(axis=1, keepdims=True) / lengths[:, None, None], X.shape)

    def similar(self, X: NDArray, lengths: NDArray, padding_mask: NDArray, config: SequenceConfig) -> NDArray:
        scores = np.einsum("btd,bsd->bts", X, X) / np.sqrt(X.shape[-1])
        visible = np.broadcast_to(padding_mask[:, None], scores.shape)
        if config.causal:
            visible = visible & np.tri(X.shape[1], dtype=bool)
        weights = softmax(np.where(visible, scores, -1e30))
        return np.einsum("bts,bsd->btd", weights, X)

    def marker(self, config: SequenceConfig):
        X, lengths, padding_mask = self.draw_features(config)
        X[:, :, 0] *= 0.5
        positions = (self.rng.random(config.num_samples) * lengths).astype(int)
        X[np.arange(config.num_samples), positions, 0] = config.marker_value
        y = (positions < lengths / 2).astype(int)
        meta = dict(padding_mask=padding_mask, lengths=lengths, marker_positions=positions)
        return X * padding_mask[..., None], y, meta
