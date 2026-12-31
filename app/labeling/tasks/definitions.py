"""Task definitions and the built-in default tasks."""

from dataclasses import asdict, dataclass, field, fields
from enum import Enum

OUTSIDE_TAG = "O"
LABEL_COLORS = ("blue", "green", "orange", "violet", "red", "yellow", "gray")


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    TOKEN = "token"
    SPAN = "span"
    CONTRASTIVE = "contrastive"
    PREFERENCE = "preference"


QUESTIONS = {
    TaskType.CLASSIFICATION: "Which label fits this sample?",
    TaskType.TOKEN: "Which words need a tag?",
    TaskType.SPAN: "Which phrases need a label?",
    TaskType.CONTRASTIVE: "How does each sample compare with the one above?",
    TaskType.PREFERENCE: "Which version is best?",
}


@dataclass
class Task:
    """
    What is labeled and how.

    Attributes
    ----------
    id : str
        Stable slug of the name; keys every saved label.
    multi_label : bool
        Several labels per sample, for classification.
    n_candidates : int
        Samples compared with each anchor, for contrastive tasks.
    archived : bool
        Hidden from labeling; saved labels stay.
    question : str
        One line shown above the editor; a general one for the type when empty.
    rubric : str
        Instructions shown beside the editor.
    label_colors : dict
        Color per label, from ``LABEL_COLORS``; by position when missing.
    label_col : str
        Dataset column holding existing labels; ``{id}_labels`` when empty.
    """

    id: str
    name: str
    type: TaskType
    labels: list[str]
    multi_label: bool = False
    n_candidates: int = 4
    archived: bool = False
    question: str = ""
    rubric: str = ""
    label_definitions: dict[str, str] = field(default_factory=dict)
    label_colors: dict[str, str] = field(default_factory=dict)
    label_col: str = ""

    @property
    def labels_column(self) -> str:
        return self.label_col or f"{self.id}_labels"

    @property
    def output_columns(self) -> list[str]:
        """Labels a model scores for each row, in order."""
        return [OUTSIDE_TAG, *self.labels] if self.type == TaskType.SPAN else list(self.labels)

    @property
    def prompt(self) -> str:
        return self.question or QUESTIONS[self.type]

    @property
    def trainable(self) -> bool:
        """Whether the app trains models for it. Preferences are exported to train generators elsewhere."""
        return self.type != TaskType.PREFERENCE

    def color(self, label: str) -> str:
        named = [name for name in self.labels if name != OUTSIDE_TAG]
        if label not in named:
            return "gray"
        return self.label_colors.get(label) or LABEL_COLORS[named.index(label) % len(LABEL_COLORS)]

    def to_dict(self) -> dict:
        return {**asdict(self), "type": self.type.value}

    @classmethod
    def from_dict(cls, saved: dict) -> "Task":
        known = {member.name for member in fields(cls)}
        return cls(**{**{key: value for key, value in saved.items() if key in known}, "type": TaskType(saved["type"])})


DEFAULT_TASKS = [
    Task(
        "sentiment", "Sentiment", TaskType.CLASSIFICATION, ["negative", "neutral", "positive"],
        question="How does the customer feel overall?",
        rubric="Judge the customer's overall feeling about the whole review, not any single sentence. "
               "If feelings are mixed, choose the one that dominates. A polite closing ('thanks') does "
               "not make an otherwise negative review positive.",
        label_definitions={
            "negative": "The customer is dissatisfied, complaining, or describing a failure.",
            "neutral": "Factual or balanced, with no clear satisfaction or dissatisfaction.",
            "positive": "The customer is satisfied, pleased, or recommending.",
        },
        label_colors={"negative": "red", "neutral": "gray", "positive": "green"},
    ),
    Task(
        "ner", "Named entities", TaskType.TOKEN, [OUTSIDE_TAG, "PER", "ORG", "LOC", "PRODUCT"],
        question="Which words name a person, organization, place or product?",
        rubric="Tag every token. Use 'O' for anything that is not a named entity. Tag each token of a "
               "multi-word name (e.g. both words of a company name). Do not tag generic nouns.",
        label_definitions={
            OUTSIDE_TAG: "Not part of any named entity.",
            "PER": "A named person (first name, surname, or full name).",
            "ORG": "A named company, team, or institution.",
            "LOC": "A named place: city, country, address, or region.",
            "PRODUCT": "A named product, model, or service.",
        },
    ),
    Task(
        "aspects", "Aspect spans", TaskType.SPAN, ["DELIVERY", "PRICE", "QUALITY", "SUPPORT"],
        question="Which phrases describe delivery, price, quality or support?",
        rubric="Select the shortest phrase that expresses an opinion or fact about an aspect. Spans may "
               "overlap when one phrase covers two aspects. If the text mentions none, save with no spans.",
        label_definitions={
            "DELIVERY": "Shipping speed, packaging condition, courier, or arrival problems.",
            "PRICE": "Cost, value for money, discounts, fees, or refunds.",
            "QUALITY": "How well the product is made or works.",
            "SUPPORT": "Interaction with customer service or help channels.",
        },
    ),
    Task(
        "similarity", "Similar to anchor", TaskType.CONTRASTIVE, ["similar", "dissimilar"],
        question="Is each sample about the same issue as the one above?",
        rubric="Compare each candidate with the anchor sample above. Decide on the underlying issue, not "
               "on shared words or tone.",
        label_definitions={
            "similar": "Describes the same underlying issue or topic as the anchor.",
            "dissimilar": "Describes a different issue or topic from the anchor.",
        },
        label_colors={"similar": "green", "dissimilar": "gray"},
    ),
]

PREFERENCE_TASK = Task(
    "best_version", "Best version", TaskType.PREFERENCE, [],
    question="Which version is best?",
    rubric="Pick the version you would send out as it is. If two are close, pick the one with fewer mistakes and "
           "answer Unsure. If none is acceptable, choose None are good rather than the least bad one.",
)
