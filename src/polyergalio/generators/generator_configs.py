"""
Arguments of every generator task, one dataclass per category. RandomDatasetGenerator.generate builds the task's config
from its keyword arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.generator_constants import (
    ClusterLayout,
    ClusterShape,
    DecisionFormat,
    FactorTask,
    RegressionTask,
    SequenceTask,
    SignalTask,
    TextCorpus,
    TextTask,
)
from polyergalio.generators.lexicon import LEXICON, Lexicon
from polyergalio.models.constants import DECISION_TYPES, TOKEN_OFFSET

if TYPE_CHECKING:
    from polyergalio.encoders.text_encoders import TextProcessor
    from polyergalio.encoders.tokenizer import SentencePieceTokenizer

# clauses per sentence, routines per story, words per passage
DEFAULT_PARTS = {
    TextCorpus.SENTENCES: (1, 2),
    TextCorpus.STORIES: (1, 1),
    TextCorpus.PASSAGES: (4, 10),
}


@dataclass
class GeneratorConfig:
    """
    Parameters
    ----------
    num_samples : rows to generate
    verbose : print a one-line summary of what was generated
    """
    num_samples: int = 1000
    verbose: bool = True


@dataclass
class RegressionConfig(GeneratorConfig):
    """
    Parameters
    ----------
    regression_task : a RegressionTask
    correlation : correlation of neighbouring features' ranks; it falls off with distance
    num_informative : features that affect the target, all when None; for additive, up to one per ResponseShape
    interaction_scale : additive, size of the interaction between the first two features, 0 for none
    """
    regression_task: RegressionTask | str = RegressionTask.LINEAR
    num_features: int = 10
    noise_scale: float = 0.5
    correlation: float = 0.0
    num_informative: Optional[int] = None
    interaction_scale: float = 1.0

    def __post_init__(self):
        self.regression_task = RegressionTask(self.regression_task)


@dataclass
class CategoricalConfig(GeneratorConfig):
    """
    Parameters
    ----------
    num_classes : classes for multiclass, labels for multilabel
    correlation : correlation of neighbouring features; it falls off with distance
    num_informative : features that affect the target, all when None
    ensure_label : multilabel, give every row at least one label
    onehot : one-hot targets for binary and multiclass
    """
    num_features: int = 10
    noise_scale: float = 0.5
    num_classes: int = 3
    correlation: float = 0.0
    num_informative: Optional[int] = None
    ensure_label: bool = True
    onehot: bool = False


@dataclass
class FactorConfig(GeneratorConfig):
    """
    Parameters
    ----------
    factor_task : a FactorTask
    num_factors : low_rank, width of the factors
    noise_scale : low_rank, deviation from the plane
    offset_scale : correlated, standard deviation of the feature means
    mixing : (factors, features) mixing matrix from an earlier call's meta, drawn when None
    """
    factor_task: FactorTask | str = FactorTask.CORRELATED
    num_features: int = 10
    num_factors: int = 2
    noise_scale: float = 0.05
    offset_scale: float = 5.0
    mixing: Optional[NDArray] = None

    def __post_init__(self):
        self.factor_task = FactorTask(self.factor_task)


@dataclass
class ClusterConfig(GeneratorConfig):
    """
    Parameters
    ----------
    cluster_layout : a ClusterLayout, clusters around centroids or the arms of a pinwheel
    num_clusters : clusters, or pinwheel arms
    noise_scale : cluster spread
    centroids : (clusters, features) fixed centroids, which set num_clusters and num_features; drawn when None
    cluster_shape : a ClusterShape for every cluster, or a sequence of them cycled across clusters
    variance_jitter : randomizes each cluster's spread per cluster and per dimension, 0 = flat noise_scale
    separation : minimum distance between drawn centroids as a multiple of noise_scale, 0 disables
    imbalance : >0 skews cluster sizes via Dirichlet concentration 1/imbalance
    outlier_fraction : fraction of samples that are uniform noise, labeled OUTLIER_LABEL
    radial_spread, tangential_spread : pinwheel, standard deviation along and across each arm
    curl_rate : pinwheel, how far each arm curls with distance from the centre
    """
    cluster_layout: ClusterLayout | str = ClusterLayout.CENTROIDS
    num_features: int = 10
    num_clusters: int = 3
    noise_scale: float = 0.5
    centroids: Optional[NDArray] = None
    cluster_shape: ClusterShape | str | Sequence = ClusterShape.GAUSSIAN
    variance_jitter: float = 0.0
    separation: float = 0.0
    imbalance: float = 0.0
    outlier_fraction: float = 0.0
    radial_spread: float = 0.3
    tangential_spread: float = 0.05
    curl_rate: float = 0.25

    def __post_init__(self):
        self.cluster_layout = ClusterLayout(self.cluster_layout)
        if self.centroids is not None:
            self.centroids = np.asarray(self.centroids, dtype=float)
            self.num_clusters, self.num_features = self.centroids.shape
        shapes = self.cluster_shape
        shapes = [shapes] if isinstance(shapes, (str, ClusterShape)) else list(shapes)
        if not shapes:
            raise ValueError("cluster_shape sequence must not be empty")
        self.cluster_shape = [ClusterShape(shapes[i % len(shapes)]) for i in range(self.num_clusters)]


@dataclass
class SignalConfig(GeneratorConfig):
    """
    Parameters
    ----------
    signal_task : a SignalTask
    num_classes : waveform, how many SignalFamily members to use, in order; orbit, how many turning rates
    noise_scale : ten times the standard deviation of the added noise
    sample_rate, freq_low, freq_high : waveform, samples per second and frequency range in Hz
    onehot : waveform and orbit, one-hot targets
    radius : orbit, radius of the circle; sqrt(2) gives unit variance per channel
    cycles : phase_mix and cued_frequency, the low and high frequency in cycles per signal
    num_channels : cued_frequency, channels per position
    """
    signal_task: SignalTask | str = SignalTask.WAVEFORM
    num_classes: int = 3
    signal_length: int = 128
    noise_scale: float = 0.5
    sample_rate: int = 1000
    freq_low: float = 5.0
    freq_high: float = 120.0
    onehot: bool = False
    radius: float = np.sqrt(2.0)
    cycles: tuple = (3, 11)
    num_channels: int = 8

    def __post_init__(self):
        self.signal_task = SignalTask(self.signal_task)
        if self.num_classes < 1:
            raise ValueError("num_classes must be at least 1")


@dataclass
class ImageConfig(GeneratorConfig):
    """
    Parameters
    ----------
    num_classes : how many ImageShape members to use, in order
    min_extent, max_extent : shape radius range, as fractions of the image
    """
    num_classes: int = 3
    noise_scale: float = 0.5
    image_size: int = 32
    min_extent: float = 0.15
    max_extent: float = 0.40
    onehot: bool = False


@dataclass
class SequenceConfig(GeneratorConfig):
    """
    Parameters
    ----------
    sequence_task : a SequenceTask
    min_seq_length, max_seq_length : range of sequence lengths; equal for a fixed length
    vocab_size : token tasks, size of the content vocabulary, special and key tokens excluded
    token_offset : token tasks, id of the first content token; 0 when no special tokens are needed
    rule : cipher, keyed_cipher, chain, keyed_chain and words, the planted rule from an earlier call's meta["rule"];
        drawn when None
    num_digits : add, digits per addend
    num_keys : keyed tasks, ciphers to choose between
    random_key_position : keyed_cipher, key anywhere in the sequence instead of first
    lag : keyed_cipher and shift, how many positions back the answer comes from
    noise_probability : chain and keyed_chain, chance that a token is replaced by a random one
    num_words, min_word_length, max_word_length : words, the dictionary
    num_features : feature tasks, width of each position
    causal : smooth, mean and similar, read only the current and earlier positions
    window : smooth, positions averaged
    marker_value : marker, value of the marked position in feature 0
    """
    sequence_task: SequenceTask | str = SequenceTask.COPY
    min_seq_length: int = 4
    max_seq_length: int = 10
    vocab_size: int = 12
    token_offset: int = TOKEN_OFFSET
    rule: Any = None
    num_digits: int = 3
    num_keys: int = 4
    random_key_position: bool = False
    lag: int = 1
    noise_probability: float = 0.0
    num_words: int = 8
    min_word_length: int = 4
    max_word_length: int = 6
    num_features: int = 10
    causal: bool = False
    window: int = 3
    marker_value: float = 4.0

    def __post_init__(self):
        self.sequence_task = SequenceTask(self.sequence_task)
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.lag < 0 or self.window < 1:
            raise ValueError("lag must be at least 0 and window at least 1")


@dataclass
class TextConfig(GeneratorConfig):
    """
    Parameters
    ----------
    num_samples : rows; None takes every one of `texts` once, in order, or 1000 new ones
    text_task : a TextTask
    corpus : a TextCorpus, what new texts look like
    num_held_out : extra texts in meta["held_out"] that share none with X; for stories, no subject either
    min_parts, max_parts : clauses per sentence, routines per story or words per passage; DEFAULT_PARTS when None
    num_themes, words_per_class : cut the lexicon down to its first themes and words, None keeps all
    num_items : passages, how many different words to draw from
    lexicon : words and phrases to build from
    texts : draw rows from these instead of new texts
    processor : TextProcessor from an earlier call's meta or build_text_processor, so repeated batches share one
        tokenizer; fitted on the texts when None
    vocab_size, max_seq_length, processor_options : tokenizer size, padded row length and further TextProcessor
        arguments, read when the processor is fitted
    """
    num_samples: Optional[int] = None
    text_task: TextTask | str = TextTask.CORPUS
    corpus: TextCorpus | str = TextCorpus.SENTENCES
    num_held_out: int = 0
    min_parts: Optional[int] = None
    max_parts: Optional[int] = None
    num_themes: Optional[int] = None
    words_per_class: Optional[int] = None
    num_items: int = 32
    lexicon: Lexicon = LEXICON
    texts: Optional[Sequence[str]] = None
    processor: Optional[TextProcessor] = None
    vocab_size: int = 2000
    max_seq_length: int = 64
    processor_options: dict = field(default_factory=dict)

    def __post_init__(self):
        self.text_task = TextTask(self.text_task)
        self.corpus = TextCorpus(self.corpus)
        shortest, longest = DEFAULT_PARTS[self.corpus]
        self.min_parts = min(shortest, self.max_parts or shortest) if self.min_parts is None else self.min_parts
        self.max_parts = max(longest, self.min_parts) if self.max_parts is None else self.max_parts
        self.lexicon = self.lexicon.limit(self.num_themes, self.words_per_class)


@dataclass
class DecisionConfig(GeneratorConfig):
    """
    Parameters
    ----------
    decision_format : a DecisionFormat, planted token ids or tokenized English questions
    decision_types : DECISION_TYPES members or values to draw
    num_choices : options per choice question
    num_levels : ordered levels per score question
    min_seq_length, max_seq_length : items in the state before the answer is planted
    row_length : padded row width, the longest row when None; a longer row raises
    vocab_size : tokens, how many different items
    num_items : text, how many different words, taken from the lexicon's object nouns
    lexicon : text, words to draw from
    tokenizer : text, fitted on the questions with at most tokenizer_size tokens when None
    """
    decision_format: DecisionFormat | str = DecisionFormat.TOKENS
    decision_types: Sequence = tuple(DECISION_TYPES)
    num_choices: int = 4
    num_levels: int = 4
    min_seq_length: int = 4
    max_seq_length: int = 10
    row_length: Optional[int] = None
    vocab_size: int = 12
    num_items: int = 32
    lexicon: Lexicon = LEXICON
    tokenizer: Optional[SentencePieceTokenizer] = None
    tokenizer_size: int = 1000

    def __post_init__(self):
        self.decision_format = DecisionFormat(self.decision_format)
        self.decision_types = tuple(DECISION_TYPES(kind) for kind in self.decision_types)
        if self.num_choices < 2 or self.num_levels < 2:
            raise ValueError("num_choices and num_levels must each be at least 2")


@dataclass
class WorldConfig(GeneratorConfig):
    """
    Parameters
    ----------
    num_samples : independent episodes
    episode_length : ticks per episode
    num_vehicles : vehicles in the arena, the controlled one included
    time_step : distance covered per tick at speed 1
    max_turn : largest heading change per tick, reached by the controlled vehicle and by any vehicle at the wall
    drift_turn : heading change per tick of a turning drifter
    switch_probability : chance per tick that a drifter redraws whether it turns left, right or not at all
    wall_radius : distance from the centre past which vehicles steer back
    """
    episode_length: int = 64
    num_vehicles: int = 3
    time_step: float = 0.15
    max_turn: float = 0.66
    drift_turn: float = 0.33
    switch_probability: float = 0.25
    wall_radius: float = 0.8
