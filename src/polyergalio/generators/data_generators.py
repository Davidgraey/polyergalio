"""
RandomDatasetGenerator: one seeded entry point for every synthetic task.

Each task category has its own module, and a dataclass in generator_configs that lists the arguments its tasks take:

    regression_tasks    regression
    categorical_tasks   binary, multiclass, multilabel
    factor_tasks        factor
    cluster_tasks       clustering
    signal_tasks        signal
    image_tasks         image
    sequence_tasks      sequence
    text_tasks          text
    decision_tasks      decision
    toy_world           world

The supported names are the enums of generator_constants.
"""
import numpy as np

from polyergalio.generators.categorical_tasks import CategoricalGenerator
from polyergalio.generators.cluster_tasks import ClusterGenerator
from polyergalio.generators.decision_tasks import DecisionGenerator
from polyergalio.generators.factor_tasks import FactorGenerator
from polyergalio.generators.generator_configs import (
    CategoricalConfig,
    ClusterConfig,
    DecisionConfig,
    FactorConfig,
    ImageConfig,
    RegressionConfig,
    SequenceConfig,
    SignalConfig,
    TextConfig,
    WorldConfig,
)
from polyergalio.generators.generator_constants import GeneratorTask
from polyergalio.generators.image_tasks import ImageGenerator
from polyergalio.generators.regression_tasks import RegressionGenerator
from polyergalio.generators.sequence_tasks import SequenceGenerator
from polyergalio.generators.signal_tasks import SignalGenerator
from polyergalio.generators.text_tasks import TextGenerator
from polyergalio.generators.toy_world import ToyWorld


class RandomDatasetGenerator:
    """
    Parameters
    ----------
    random_seed : seeds `rng`, the one stream every task draws from
    """
    def __init__(self, random_seed: int = 42):
        self.rng = np.random.default_rng(random_seed)
        categorical = CategoricalGenerator(self.rng)
        self.tasks = {
            GeneratorTask.REGRESSION: (RegressionConfig, RegressionGenerator(self.rng).generate),
            GeneratorTask.BINARY: (CategoricalConfig, categorical.binary),
            GeneratorTask.MULTICLASS: (CategoricalConfig, categorical.multiclass),
            GeneratorTask.MULTILABEL: (CategoricalConfig, categorical.multilabel),
            GeneratorTask.FACTOR: (FactorConfig, FactorGenerator(self.rng).generate),
            GeneratorTask.CLUSTERING: (ClusterConfig, ClusterGenerator(self.rng).generate),
            GeneratorTask.SIGNAL: (SignalConfig, SignalGenerator(self.rng).generate),
            GeneratorTask.IMAGE: (ImageConfig, ImageGenerator(self.rng).generate),
            GeneratorTask.SEQUENCE: (SequenceConfig, SequenceGenerator(self.rng).generate),
            GeneratorTask.TEXT: (TextConfig, TextGenerator(self.rng).generate),
            GeneratorTask.DECISION: (DecisionConfig, DecisionGenerator(self.rng).generate),
            GeneratorTask.WORLD: (WorldConfig, ToyWorld(self.rng).generate),
        }

    def generate(self, task: GeneratorTask | str, **kwargs):
        """
        Parameters
        ----------
        task : a GeneratorTask or its value
        kwargs : fields of the task's config dataclass

        Returns
        -------
        X, y and a meta dict with whatever was planted
        """
        config_class, generate = self.tasks[GeneratorTask(task)]
        return generate(config_class(**kwargs))


def plot_signals(X, y, meta) -> None:
    """One example waveform per family."""
    families = meta["class_names"]
    figure, panels = plt.subplots(len(families), 1, figsize=(10, 2 * len(families)))
    for index, family in enumerate(families):
        pick = np.flatnonzero(y == index)[0]
        panels[index].plot(X[pick])
        panels[index].set_title(f"{family}, planted {meta['frequencies'][pick]:.1f} Hz")
        panels[index].set_xticks([])
    figure.tight_layout()


def plot_images(X, y, meta) -> None:
    """Four examples per shape."""
    shapes = meta["class_names"]
    figure, panels = plt.subplots(len(shapes), 4, figsize=(8, 2 * len(shapes)))
    for row, shape in enumerate(shapes):
        for column, pick in enumerate(np.flatnonzero(y == row)[:4]):
            panels[row, column].imshow(X[pick], cmap="gray")
            panels[row, column].set_xticks([])
            panels[row, column].set_yticks([])
        panels[row, 0].set_ylabel(shape)
    figure.tight_layout()


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from polyergalio.generators.generator_constants import SequenceTask, TextCorpus, TextTask

    gen = RandomDatasetGenerator(random_seed=123)
    gen.generate("regression", num_samples=100)
    gen.generate("binary", num_samples=200, num_features=5, onehot=True)
    gen.generate("multiclass", num_samples=200, num_classes=4)
    gen.generate("multilabel", num_samples=100, num_features=4, num_classes=4)
    gen.generate("factor", factor_task="low_rank", num_samples=100)
    gen.generate("clustering", num_samples=150, num_features=2, num_clusters=4)
    signals = gen.generate("signal", num_samples=120, signal_length=256, num_classes=5)
    images = gen.generate("image", num_samples=120, num_classes=4)
    for sequence_task in SequenceTask:
        gen.generate("sequence", sequence_task=sequence_task, num_samples=100)
    for corpus in TextCorpus:
        texts, _, _ = gen.generate("text", corpus=corpus, num_samples=100)
        print(f"  {texts[0]}")
    _, _, text_meta = gen.generate("text", text_task="reconstruction", num_samples=100)
    for text_task in TextTask:
        gen.generate("text", text_task=text_task, texts=text_meta["texts"], processor=text_meta["processor"])
    gen.generate("decision", num_samples=100)
    _, _, decision_meta = gen.generate("decision", decision_format="text", num_samples=100)
    print(f"  {decision_meta['questions'][0]}")
    gen.generate("world", num_samples=10)

    plot_signals(*signals)
    plot_images(*images)
    plt.show()
