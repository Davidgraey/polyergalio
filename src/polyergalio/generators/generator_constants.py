from enum import Enum, IntEnum

# floor for the signal duration, so a length-1 request cannot divide by zero
EPSILON_TIME = 1e-12
OUTLIER_LABEL = -1


class GeneratorTask(Enum):
    """What RandomDatasetGenerator.generate accepts as its task."""
    REGRESSION = "regression"
    BINARY = "binary"
    MULTICLASS = "multiclass"
    MULTILABEL = "multilabel"
    FACTOR = "factor"
    CLUSTERING = "clustering"
    SIGNAL = "signal"
    IMAGE = "image"
    SEQUENCE = "sequence"
    TEXT = "text"
    DECISION = "decision"
    WORLD = "world"


class RegressionTask(Enum):
    LINEAR = "linear"
    ADDITIVE = "additive"


class ResponseShape(Enum):
    """Shapes of the additive regression task's effects over [0, 1], in the order features take them."""
    SINE = "sine"
    STEP = "step"
    VALLEY = "valley"
    RAMP = "ramp"


class FactorTask(Enum):
    CORRELATED = "correlated"
    DRIFT = "drift"
    LOW_RANK = "low_rank"


class ClusterLayout(Enum):
    CENTROIDS = "centroids"
    PINWHEEL = "pinwheel"


class ClusterShape(Enum):
    GAUSSIAN = "gaussian"
    ELONGATED = "elongated"
    DISC = "disc"
    RECT = "rect"
    CROSS = "cross"
    RING = "ring"
    MOON = "moon"


class ImageShape(Enum):
    DISC = "disc"
    RECT = "rect"
    CROSS = "cross"
    RING = "ring"


class SignalTask(Enum):
    WAVEFORM = "waveform"
    ORBIT = "orbit"
    PHASE_MIX = "phase_mix"
    CUED_FREQUENCY = "cued_frequency"


class SignalFamily(Enum):
    TONE = "tone"
    MULTITONE = "multitone"
    CHIRP = "chirp"
    DAMPED = "damped"
    NOISE = "noise"


class SequenceTask(Enum):
    COPY = "copy"
    REVERSE = "reverse"
    SORT = "sort"
    CIPHER = "cipher"
    ADD = "add"
    KEYED_CIPHER = "keyed_cipher"
    CHAIN = "chain"
    KEYED_CHAIN = "keyed_chain"
    WORDS = "words"
    SHIFT = "shift"
    SMOOTH = "smooth"
    MEAN = "mean"
    SIMILAR = "similar"
    MARKER = "marker"


class TextCorpus(Enum):
    SENTENCES = "sentences"
    STORIES = "stories"
    PASSAGES = "passages"


class TextTask(Enum):
    """The distortions share their values with encoders.text_encoders.DistortionTask."""
    CORPUS = "corpus"
    RECONSTRUCTION = "reconstruction"
    NEXT_TOKEN = "next_token"
    CLOZE = "cloze"
    NEXT_SENTENCE = "next_sentence"
    SPAN_BOUNDARY = "span_boundary"
    REPLACED_TOKEN = "replaced_token"
    TOKEN_DELETION = "token_deletion"
    TEXT_INFILLING = "text_infilling"


class DecisionFormat(Enum):
    TOKENS = "tokens"
    TEXT = "text"


class VehicleFeature(IntEnum):
    """Column of each feature within one vehicle's part of a world frame."""
    X = 0
    Y = 1
    COS = 2
    SIN = 3
    SPEED = 4


class VehicleAction(IntEnum):
    TURN = 0
    ACCELERATE = 1
